"""Stage 7: simulate every predictor on every scored retrieval window.

Unit of work: (pipeline, dataset). Seed-independent configs (A1, oracles, A3 grid) go to
work/sim/{pipe}_{ds}_indep.parquet; configs that learn on the train half go to
work/sim/{pipe}_{ds}_seed{s}.parquet. Hyperparameters are picked later from train rows (Stage 9).
"""
import json

import numpy as np
import pandas as pd
from numba import njit
from sklearn.linear_model import LinearRegression, RidgeCV

from common import DATASETS, WORK, is_done, load_index, mark_done, save_df, status
from sim_core import A1_DEPTH, VM_CAP_GB, budget_bytes, target_weights

STAGE = 'sim'
PIPES = ['selfrag', 'iter', 'subq', 'hyde']
BUDGETS = [1.25, 2.5, 3.0, 7.0, 10.0]
NPROBES = [256, 128, 512]
KS = [4, 8, 16]
AS = [0.25, 0.5, 0.75]
LAMBDAS = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]  # A5 weight in standardized units
UNIT = 2 ** 18  # knapsack unit, 256 KiB
CAP = budget_bytes(VM_CAP_GB)
C, NB = load_index()
NB = NB.astype(np.int64)


# ---------------- inner loops ----------------
@njit(cache=True)
def fill(orders, allow, nbytes, cached, used, cap):
    """TeleRAG skip-and-continue greedy over decision steps; allow[s] is the cumulative
    allowance for this window after step s. Mutates cached; returns new cumulative used."""
    spent = 0
    for s in range(orders.shape[0]):
        lim = allow[s]
        for j in range(orders.shape[1]):
            c = orders[s, j]
            if cached[c]:
                continue
            b = nbytes[c]
            if used + b > cap or spent + b > lim:
                continue
            cached[c] = True
            spent += b
            used += b
    return used


@njit(cache=True)
def knap(vals, units, cap_units):
    n = len(vals)
    dp = np.zeros(cap_units + 1)
    keep = np.zeros((n, cap_units + 1), np.bool_)
    for i in range(n):
        w, v = units[i], vals[i]
        for c in range(cap_units, w - 1, -1):
            if dp[c - w] + v > dp[c]:
                dp[c] = dp[c - w] + v
                keep[i, c] = True
    sel = np.zeros(n, np.bool_)
    c = cap_units
    for i in range(n - 1, -1, -1):
        if keep[i, c]:
            sel[i] = True
            c -= units[i]
    return sel


def oracle(vals, cached, used, budget):
    """Best of MiB-unit DP and value-per-byte greedy (ties: larger first). Mutates cached."""
    cand = np.flatnonzero((vals > 0) & ~cached)
    capb = min(budget, CAP - used)
    if len(cand) == 0 or capb <= 0:
        return used
    v, b = vals[cand], NB[cand]
    o = np.lexsort((-b, -v / b))
    g = np.zeros(len(cand), bool)
    spent = 0
    for i in o:
        if spent + b[i] <= capb:
            g[i], spent = True, spent + b[i]
    d = knap(v, np.ceil(b / UNIT).astype(np.int64), int(capb // UNIT))
    left = capb - b[d].sum()  # repair: rounding up leaves slack, fill it by value per byte
    for i in o:
        if not d[i] and b[i] <= left:
            d[i], left = True, left - b[i]
    sel = d if v[d].sum() > v[g].sum() else g
    assert b[sel].sum() <= capb
    cached[cand[sel]] = True
    return used + int(b[sel].sum())


def top(scores):
    """Top A1_DEPTH cluster ids per row, best first."""
    s = np.atleast_2d(scores)
    return np.argsort(-s, axis=1, kind='stable')[:, :A1_DEPTH].astype(np.int32)


def by_table(order, table):
    """Re-rank a top-1024 order by (learned chance at that rank bucket) / bytes."""
    ratio = table[np.arange(len(order)) // 8] / NB[order]
    return order[np.argsort(-ratio, kind='stable')]


def zs(x):
    return (x - x.mean()) / (x.std() + 1e-12)


# ---------------- data ----------------
def window(qid, rnd, T, pf, qo, ck, cs, qwords):
    """One scored retrieval window from its embeddings (prefetch query, q-out rows, checkpoints)."""
    w = {'qid': qid, 'round': rnd, 'T': T, 'pf': pf, 'qout_mean': qo.mean(0),
         's_pf': pf @ C.T, 's_ck': ck @ C.T if len(ck) else np.zeros((0, len(C))), 'cs': cs,
         'qwords': qwords, 'tg': {}}
    s_qo = qo @ C.T
    for npb in NPROBES:
        wh, wb = target_weights(s_qo, NB, npb)
        w['tg'][npb] = (wh, wb, wh > 0)
    return w


def load_windows(pipe, ds, qids=None):
    """Windows grouped per question, rounds in order; qids limits loading to those questions."""
    qs = {}
    for l in open(WORK / 'questions' / f'{ds}.jsonl'):
        r = json.loads(l)
        qs[r['qid']] = r['question']
    wins = []
    for f in sorted((WORK / 'encoded').glob(f'{pipe}_{ds}_*.npz')):
        z = np.load(f)
        for m, pf in zip(json.loads(str(z['meta'])), z['pf']):
            qid, rnd = m['key'].rsplit('|', 1)
            if qids is not None and qid not in qids:
                continue
            qo = z['qout'][m['qout'][0]:m['qout'][1]]
            ck = z['ck'][m['ck'][0]:m['ck'][1]]
            wins.append(window(qid, int(rnd), m['n_tokens'], pf, qo, ck, m['ckpts'], len(qs[qid].split())))
    by_q = {}
    for w in wins:
        by_q.setdefault(w['qid'], []).append(w)
    return [sorted(v, key=lambda w: w['round']) for _, v in sorted(by_q.items())]


def stream_steps(w, base, a, k, table=None):
    """Causal A3 schedule: orders per decision point and allowance fractions. The decision at token d only
    sees the first d tokens; the full output is never used to choose bytes."""
    T = w['T']
    pts = list(range(0, T, k)) if T > 0 else [0]
    nxt = pts[1:] + [T]
    frac = np.array([min(n, T) / T for n in nxt]) if T > 0 else np.array([1.0])
    row = {c: i for i, c in enumerate(w['cs'])}
    S = np.stack([base] + [a * base + (1 - a) * w['s_ck'][row[d]] for d in pts[1:]])
    orders = top(S)
    if table is not None:
        orders = np.stack([by_table(o, table) for o in orders])
    return orders, frac


def run_policy(qwins, steps_fn, rows, name, scale=None):
    """steps_fn(w) -> (orders, frac). Fills for every budget, scores every nprobe."""
    for B in BUDGETS:
        cached, used, acc = np.zeros(len(C), bool), 0, {n: [0.0, 0.0, 0] for n in NPROBES}
        for w in qwins:
            orders, frac = steps_fn(w)
            Bw = budget_bytes(B) * (1.0 if scale is None else scale[w['qid'], w['round']])
            used = fill(orders, (Bw * frac).astype(np.int64), NB, cached, used, CAP)
            for n in NPROBES:
                wh, wb, um = w['tg'][n]
                acc[n][0] += wh[cached].sum()
                acc[n][1] += wb[cached].sum()
                acc[n][2] += int(NB[um & ~cached].sum())
        for n in NPROBES:
            rows.append((qwins[0]['qid'], name, B, n, acc[n][0] / len(qwins), acc[n][1] / len(qwins), acc[n][2]))


def oracle_run(qwins, B, n, idx, look):
    """One oracle pass over a question's windows: (hit, byte_cov, missed_bytes, cached, used)."""
    cached, used, h, by, miss = np.zeros(len(C), bool), 0, 0.0, 0.0, 0
    for i, w in enumerate(qwins):
        wh, wb, um = w['tg'][n]
        vals = sum(x['tg'][n][idx] for x in qwins[i:]) if look else w['tg'][n][idx]
        used = oracle(vals, cached, used, budget_bytes(B))
        h, by, miss = h + wh[cached].sum(), by + wb[cached].sum(), miss + int(NB[um & ~cached].sum())
    return h / len(qwins), by / len(qwins), miss, cached, used


def best_oracle(qwins, B, n, idx):
    """Per-round oracle; for multi-round questions also a lookahead variant (a round values a cluster by
    its weight in this and every later round, since cached clusters persist). Keep the better (first on ties)."""
    runs = [oracle_run(qwins, B, n, idx, look) for look in ((False, True) if len(qwins) > 1 else (False,))]
    return max(runs, key=lambda r: r[idx])


def run_oracles(qwins, rows):
    for B in BUDGETS:
        for n in NPROBES:
            for name, idx in (('A2a', 0), ('A2b', 1)):
                rows.append((qwins[0]['qid'], name, B, n) + best_oracle(qwins, B, n, idx)[:3])


COLS = ['qid', 'config', 'budget_gb', 'nprobe', 'hit', 'byte_cov', 'missed_bytes']


def simulate_indep(Q):
    rows = []
    for qwins in Q:
        run_policy(qwins, lambda w: (top(w['s_pf']), np.array([1.0])), rows, 'A1')
        run_oracles(qwins, rows)
        for a in AS:
            cache = {}  # k = 8, 16 reuse the k = 4 orders
            for k in KS:
                def fn(w, a=a, k=k):
                    key = (w['round'], a)
                    if key not in cache:
                        cache[key] = stream_steps(w, w['s_pf'], a, 4)
                    o4, f4 = cache[key]
                    T = w['T']
                    if T == 0:
                        return o4, f4
                    pts = list(range(0, T, k))
                    nxt = pts[1:] + [T]
                    return o4[[p // 4 for p in pts]], np.array([n / T for n in nxt])
                run_policy(qwins, fn, rows, f'A3_a{a}_k{k}')
    return pd.DataFrame(rows, columns=COLS)


def drift_scores(pf, ridge):
    """A6: cluster scores of q-in plus the predicted drift."""
    return (pf + ridge.predict(pf[None])[0]) @ C.T


def fit(Q, train):
    """Seed-dependent models from the train half."""
    tw = [w for qw in Q if qw[0]['qid'] in train for w in qw]
    m = {}
    rounds = sorted({w['round'] for w in tw})
    # drift = q-out - q-in, so ridge shrinkage falls back to A1's q-in rather than to the mean query
    Xtr = np.stack([w['pf'] for w in tw])
    ridge = RidgeCV(alphas=[0.1, 1, 10, 100, 1000]).fit(Xtr, np.stack([w['qout_mean'] for w in tw]) - Xtr)
    m['ridge'] = ridge
    for name, key in (('A4', 's_pf'), ('best', 'drift')):
        m[name] = {}
        for r in rounds:
            tab = np.zeros(A1_DEPTH // 8)
            ws = [w for w in tw if w['round'] == r]
            for w in ws:
                s = w['s_pf'] if key == 's_pf' else drift_scores(w['pf'], ridge)
                o = top(s)[0]
                tab += w['tg'][256][0][o].reshape(-1, 8).mean(1)
            m[name][r] = tab / len(ws) + 1e-12
    cnt = np.zeros(len(C))
    for w in tw:
        cnt += w['tg'][256][2]
    m['pop'] = zs(np.log1p(cnt))
    X = lambda w: [w['qwords'], w['round']]
    m['len'] = LinearRegression().fit(np.array([X(w) for w in tw]), np.array([w['T'] for w in tw]))
    m['X'] = X
    return m


def prepare_seed(Q, train):
    """Fit the seed's models, set every window's s_drift, and the A7 scale factors (predicted, oracle)."""
    m = fit(Q, train)
    for qw in Q:
        for w in qw:
            w['s_drift'] = drift_scores(w['pf'], m['ridge'])
    # A7 scale factors: normalized within the scored set (train or test) so its mean budget is B
    scale_pred, scale_orc = {}, {}
    for part in (True, False):
        ws = [w for qw in Q for w in qw if (qw[0]['qid'] in train) == part]
        p = np.maximum(m['len'].predict(np.array([m['X'](w) for w in ws])), 1.0)
        t = np.array([w['T'] for w in ws], float)
        for w, pi, ti in zip(ws, p / p.mean(), t / max(t.mean(), 1e-9)):
            scale_pred[w['qid'], w['round']] = pi
            scale_orc[w['qid'], w['round']] = ti
    return m, scale_pred, scale_orc


def simulate_seed(Q, train, pipe):
    m, scale_pred, scale_orc = prepare_seed(Q, train)
    one = np.array([1.0])
    rows = []
    for qwins in Q:
        run_policy(qwins, lambda w: (by_table(top(w['s_pf'])[0], m['A4'][w['round']])[None], one), rows, 'A4')
        for lam in LAMBDAS:
            run_policy(qwins, lambda w, lam=lam: (top(zs(w['s_pf']) + lam * m['pop']), one), rows, f'A5_l{lam}')
        run_policy(qwins, lambda w: (top(w['s_drift']), one), rows, 'A6')
        if pipe != 'selfrag':
            run_policy(qwins, lambda w: (top(w['s_pf']), one), rows, 'A7', scale_pred)
            run_policy(qwins, lambda w: (top(w['s_pf']), one), rows, 'A7_oracle_len', scale_orc)
        for a in AS:
            cache = {}

            def fn(w, a=a):
                if w['round'] not in cache:
                    cache[w['round']] = stream_steps(w, w['s_drift'], a, 4, m['best'][w['round']])
                return cache[w['round']]
            run_policy(qwins, fn, rows, f'Best_a{a}_a7off')
            if pipe != 'selfrag':
                run_policy(qwins, fn, rows, f'Best_a{a}_a7on', scale_pred)
    return pd.DataFrame(rows, columns=COLS)


def run_cell(cell):
    pipe, ds = cell
    splits = pd.read_parquet(WORK / 'questions' / 'splits.parquet')
    files = [WORK / STAGE / f'{pipe}_{ds}_indep.parquet'] + [WORK / STAGE / f'{pipe}_{ds}_seed{s}.parquet' for s in (0, 1, 2)]
    if all(f.exists() for f in files):
        return
    Q = load_windows(pipe, ds)
    if not files[0].exists():
        save_df(files[0], simulate_indep(Q))
    for s in (0, 1, 2):
        if not files[s + 1].exists():
            train = set(splits.qid[(splits.dataset == ds) & (splits[f'split_{s}'] == 'train')])
            save_df(files[s + 1], simulate_seed(Q, train, pipe))
    status(f'Stage 7 sim {pipe} {ds}: {len(Q)} questions, {sum(len(q) for q in Q)} windows')


def main(pipes=PIPES, datasets=DATASETS, done=True, workers=4):
    if is_done(STAGE):
        return
    cells = [(p, ds) for p in pipes for ds in datasets]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:  # about 1.5 GB per worker for HyDE cells
            pool.map(run_cell, cells, chunksize=1)
    else:
        for c in cells:
            run_cell(c)
    if done:
        mark_done(STAGE)


if __name__ == '__main__':
    main()
