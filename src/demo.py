"""Demo: stream a saved Llama rewrite and watch TeleRAG (A1) and Best prefetch IVF clusters.

Replay (default) reads only work/ and results/: no network, no model. --live rewrites with Ollama and
encodes partial rewrites with Contriever on the fly. Predictors, training and scoring are Stage 7's.
usage: python src/demo.py [--pipeline P] [--dataset D] [--qid ID | --random] [--budget GB] [--speed X] [--live]
       python src/demo.py --selfcheck
"""
import argparse
import io
import json
import os
import pickle
import sys
import time
from contextlib import redirect_stdout
from functools import lru_cache

# `python src/demo.py` with a Python that lacks the project's packages: rerun under the project's .venv
_VENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '.venv')
_VENV_PY = os.path.join(_VENV, 'bin', 'python')  # a symlink to the base Python, so compare prefixes, not this path
if os.path.exists(_VENV_PY) and os.path.realpath(sys.prefix) != os.path.realpath(_VENV):
    os.execv(_VENV_PY, [_VENV_PY, os.path.abspath(__file__), *sys.argv[1:]])
# the demo replays the simulation's files, which only a full run creates
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not os.path.exists(os.path.join(os.environ.get('STUDY_WORK', os.path.join(_ROOT, 'work')), 'sim', '_DONE')):
    sys.exit('The demo needs the outputs of a full run. Run ./run_all.sh first (see README.md, about 11 hours),\n'
             'or read results/demo/demo_replay.txt for a saved run of the demo.')

import numpy as np
import pandas as pd

import s7_simulate as s7
from common import DATASETS, GB, RESULTS, WORK, atomic_write, read_jsonl
from sim_core import budget_bytes

SPLIT, NPROBE = 0, 256  # learned predictors train on the train half of split seed 0
NAMES = {'hyde': 'HyDE', 'subq': 'SubQuestion', 'iter': 'Iter-RetGen'}
DS = {'nq': 'NQ', 'hotpotqa': 'HotpotQA', 'triviaqa': 'TriviaQA'}
PREDS = ['A1', 'A4', 'A3', 'Best', 'A2a']
LABEL = {'A1': 'TeleRAG (A1)', 'A4': 'A4 size-aware', 'A3': 'A3 streaming', 'Best': 'Best', 'A2a': 'Oracle (A2a)'}
FAMILY = {'A1': 'A1', 'A4': 'A4', 'A3': 'A3_k4', 'Best': 'Best', 'A2a': 'A2a'}  # names in chosen_configs.csv
TTY = sys.stdout.isatty()
WIDTH = 96  # wrapped text is indented by 2, so no line passes 100 columns


def col(code, s):
    return f'\033[{code}m{s}\033[0m' if TTY else s


def clean(s):
    return s.replace('\u2014', ', ').replace('\u2013', '-')  # no long dashes on screen or in transcripts


# ---------------- data and predictors (all from Stage 7) ----------------
def configs(pipe, ds, B):
    c = pd.read_csv(RESULTS / 'chosen_configs.csv')
    c = c[(c.pipeline == pipe) & (c.dataset == ds) & (c.seed == SPLIT) & (c.budget_gb == B)]
    cfg = dict(zip(c.predictor, c.config))
    return {p: cfg[FAMILY[p]] for p in PREDS}


def model(pipe, ds):
    """Seed-0 models and A7 scales exactly as s7.simulate_seed fits them, cached under work/demo/."""
    f = WORK / 'demo' / f'model_{pipe}_{ds}_seed{SPLIT}.pkl'
    if not f.exists():
        print(f'One-time training for {pipe} {ds} (cached in {f.relative_to(WORK.parent)})...', flush=True)
        splits = pd.read_parquet(WORK / 'questions' / 'splits.parquet')
        train = set(splits.qid[(splits.dataset == ds) & (splits[f'split_{SPLIT}'] == 'train')])
        m, scale, _ = s7.prepare_seed(s7.load_windows(pipe, ds), train)
        keep = {'ridge': m['ridge'], 'A4': m['A4'], 'best': m['best'], 'scale': scale}
        atomic_write(f, lambda fh: pickle.dump(keep, fh))
    return pickle.loads(f.read_bytes())


def policy(cfg, m):
    """(steps_fn, A7 scale) for a chosen config, built as s7.simulate_indep / simulate_seed build it."""
    one = np.array([1.0])
    if cfg == 'A1':
        return (lambda w: (s7.top(w['s_pf']), one)), None
    if cfg == 'A4':
        return (lambda w: (s7.by_table(s7.top(w['s_pf'])[0], m['A4'][w['round']])[None], one)), None
    a = float(cfg.split('_a')[1].split('_')[0])
    if cfg.startswith('A3'):
        return (lambda w: s7.stream_steps(w, w['s_pf'], a, 4)), None
    return (lambda w: s7.stream_steps(w, w['s_drift'], a, 4, m['best'][w['round']])), (m['scale'] if cfg.endswith('a7on') else None)


def play(qwins, steps_fn, B, scale=None):
    """s7.run_policy at one budget, one decision step at a time: per window, (cached, used) after each step."""
    cached, used, out = np.zeros(len(s7.C), bool), 0, []
    for w in qwins:
        orders, frac = steps_fn(w)
        Bw = budget_bytes(B) * (1.0 if scale is None else scale[w['qid'], w['round']])
        allow, used0, snaps = (Bw * frac).astype(np.int64), used, []
        for s in range(len(orders)):
            # fill counts bytes spent from 0 on every call, so pass what is left of this window's allowance
            used = s7.fill(np.ascontiguousarray(orders[s:s + 1]), allow[s:s + 1] - (used - used0), s7.NB, cached, used, s7.CAP)
            snaps.append((cached.copy(), used))
        out.append(snaps)
    return out


def score(qwins, cfgs, m, B):
    """Per predictor: (clusters, bytes, hit rate) and the per-step snapshots; hit as s7 scores it."""
    res, snaps = {}, {}
    for p in PREDS:
        if p == 'A2a':
            h, _, _, cached, used = s7.best_oracle(qwins, B, NPROBE, 0)
        else:
            fn, scale = policy(cfgs[p], m)
            snaps[p] = play(qwins, fn, B, scale)
            cached, used = snaps[p][-1][-1]
            h = sum(w['tg'][NPROBE][0][s[-1][0]].sum() for w, s in zip(qwins, snaps[p])) / len(qwins)
        res[p] = (int(cached.sum()), used, h)
    return res, snaps


def questions(ds):
    return {r['qid']: r['question'] for r in map(json.loads, open(WORK / 'questions' / f'{ds}.jsonl'))}


@lru_cache
def gen_rows(pipe, ds):
    return read_jsonl(WORK / 'gen' / f'{pipe}_{ds}.jsonl')


def generations(pipe, ds, qid):
    return sorted((r for r in gen_rows(pipe, ds) if r['qid'] == qid), key=lambda r: r['round'])


def candidates(pipe, datasets, B):
    """Per-question test-half hit rates of the chosen configs (rows: (dataset, qid), columns: PREDS)."""
    splits = pd.read_parquet(WORK / 'questions' / 'splits.parquet')
    test = set(splits.qid[splits[f'split_{SPLIT}'] == 'test'])
    out = []
    for ds in datasets:
        cfg = configs(pipe, ds, B)
        f = [('budget_gb', '==', B), ('nprobe', '==', NPROBE)]
        d = pd.concat([pd.read_parquet(WORK / 'sim' / f'{pipe}_{ds}_{x}.parquet', filters=f) for x in ('indep', f'seed{SPLIT}')])
        d = d[d.qid.isin(test)].pivot(index='qid', columns='config', values='hit')
        out.append(pd.DataFrame({p: d[cfg[p]] for p in PREDS}).assign(dataset=ds))
    return pd.concat(out).reset_index().set_index(['dataset', 'qid'])


def study(pipe, B):
    s = pd.read_csv(RESULTS / 'summary.csv')
    s = s[(s.pipeline == pipe) & (s.dataset == 'all') & (s.budget_gb == B) & (s.nprobe == NPROBE)].set_index(['predictor', 'metric'])['mean']
    return {p: s[p, 'hit'] for p in PREDS}, s['Best', 'gap_closed_hit']


def gap(r):
    den = r['A2a'] - r['A1']
    return (r['Best'] - r['A1']) / den if den > 0.01 else np.nan  # as s9: undefined within 1 point


def pick(pipe, datasets, B, rng=None):
    """Default: the seed-0 test question whose A1, A4, A3, Best and oracle hit rates are closest (L2) to the
    study-wide means, with gap closed within 10 points of the study-wide gap and no long dash in its text."""
    c = candidates(pipe, datasets, B)
    if rng is not None:
        return c.index[rng.integers(len(c))]
    means, g = study(pipe, B)
    c['dist'] = np.sqrt(sum((c[p] - means[p]) ** 2 for p in PREDS))
    c = c[(c.apply(gap, axis=1) - g).abs() <= 0.10].sort_values('dist', kind='stable')
    for ds, qid in c.index:
        if not any(ch in ''.join(r['output_text'] for r in generations(pipe, ds, qid)) for ch in '\u2013\u2014'):
            return ds, qid


# ---------------- screen ----------------
class Screen:
    """Word-wrapped streaming text with a live status line under it (TTY), or plain lines (pipe)."""

    def __init__(self):
        self.cur, self.status, self.last = '', '', 0
        if TTY:
            sys.stdout.write('\n')

    def add(self, piece):
        done = []
        for i, part in enumerate(clean(piece).split('\n')):
            if i and self.cur.strip():
                done.append(self.cur)
                self.cur = ''
            self.cur += part if self.cur else part.lstrip()
            while len(self.cur) > WIDTH:
                j = self.cur.rfind(' ', 0, WIDTH + 1)
                j = j if j > 0 else WIDTH
                done.append(self.cur[:j])
                self.cur = self.cur[j:].lstrip()
        return done

    def show(self, done, status, t, end=False):
        self.status = status
        if TTY:
            sys.stdout.write('\r\033[K\033[A\r\033[K' + ''.join(f'  {l}\n' for l in done) + f'  {self.cur}\n{status}')
            if end:
                sys.stdout.write('\n')
        else:  # transcript: text lines, plus the status every 64 tokens and at the end
            for l in done:
                print(f'  {l}')
            if end and self.cur:
                print(f'  {self.cur}')
            if end or t == 0 or (done and t - self.last >= 64):
                print(f'    {status}')
                self.last = t
        sys.stdout.flush()


def status_line(t, T, a1, best, prev, wh):
    def part(name, code, snap):
        cached, used = snap
        h = f' hit {100 * wh[cached].sum():3.0f}%' if wh is not None else ''
        return col(code, f'{name} {cached.sum():4d} clusters {used / GB:4.2f} GiB{h}')
    new = int((best[0] & ~prev[0]).sum())
    return f'[{t:3d}/{T:3d} tok] ' + part('TeleRAG', 34, a1) + ' | ' + part('Best', 33, best) + f' +{new}'


# ---------------- replay and live ----------------
def replay(qwins, gens, snaps, speed):
    for i, (w, g) in enumerate(zip(qwins, gens)):
        if len(qwins) > 1:
            print(col(1, f'Generation {i + 1} of {len(qwins)} (retrieval round {w["round"] + 1}):'))
        toks, T = g['tokens'], w['T']
        dt = (g['t_end'] - g['t_start']) / T if T and g['t_end'] > g['t_start'] else 0.025
        scr, A1, Bs = Screen(), snaps['A1'][i][0], snaps['Best'][i]
        for t in range(T + 1):
            done = scr.add(toks[t - 1]) if t else []
            k = min(t // 4, len(Bs) - 1)  # latest decision point: a re-rank every 4 tokens
            scr.show(done, status_line(t, T, A1, Bs[k], Bs[max(k - 1, 0)], w['tg'][NPROBE][0]), t, t == T)
            if t < T:
                time.sleep(dt / speed)


def live_setup():
    """(client, model, options, encoder), or None after one line explaining the fallback."""
    try:
        import ollama
        from s5_gen import MODEL, OPTS
        ollama.Client(timeout=3).show(MODEL)
    except Exception as e:
        print(col(31, f'Live mode unavailable (Ollama or its model not reachable: {type(e).__name__}); replaying.'))
        return None
    import logging
    logging.getLogger('torch.distributed.elastic.multiprocessing.redirects').setLevel(logging.ERROR)  # a 140-column macOS note
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('ENC_DEVICE', 'cpu')  # Contriever on the LLM's GPU slows generation
    try:
        import transformers
        transformers.utils.logging.disable_progress_bar()  # no "Loading weights" bar on the projector
        from common import Encoder
        enc = Encoder()
    except Exception as e:
        print(col(31, f'Live mode unavailable (Contriever not loadable offline: {type(e).__name__}); replaying.'))
        return None
    return ollama.Client(timeout=60), MODEL, OPTS, enc


def live(setup, pipe, q, qid, gens, m, cfgs, B):
    """Regenerate every round with the saved prompt; returns windows built from the fresh text."""
    import s6_encode as s6
    cli, name, opts, enc = setup
    best_fn, scale = policy(cfgs['Best'], m)
    a1_fn = policy('A1', m)[0]
    wins, a0 = [], ''
    for i, g in enumerate(gens):
        rnd = g['round']
        if len(gens) > 1:
            print(col(1, f'Generation {i + 1} of {len(gens)} (retrieval round {rnd + 1}):'))
        pf = enc.encode([s6.prefetch_text(pipe, q, rnd, a0)])[0]
        base = {'qid': qid, 'round': rnd, 's_pf': pf @ s7.C.T, 's_drift': s7.drift_scores(pf, m['ridge'])}
        A1 = play(wins + [dict(base, T=0, cs=[], s_ck=np.zeros((0, len(s7.C))))], a1_fn, B)[-1][0]
        scr, toks, ck = Screen(), [], []

        def decide(t):
            """Best's state after its latest decision point with t tokens seen. shortcut: T is unknown
            mid-stream, so the allowance assumes the saved length; the table uses the true T. Unseen
            checkpoints are padded with the latest one; the current decision never reads them."""
            Tp = max(g['n_tokens'], t, 1)
            cs = list(range(4, Tp, 4))
            rows = (ck + [ck[-1] if ck else pf] * len(cs))[:len(cs)]
            Bs = play(wins + [dict(base, T=Tp, cs=cs, s_ck=np.array(rows).reshape(-1, len(pf)) @ s7.C.T)], best_fn, B, scale)[-1]
            return Bs[min(t // 4, len(Bs) - 1)]
        snap = prev = decide(0)
        scr.show([], status_line(0, g['n_tokens'], A1, snap, prev, None), 0)
        stream = cli.chat(model=name, messages=g['prompt'], stream=True, options=opts)  # same prompt and options as s5_gen
        for t, ch in enumerate((c for c in stream if c['message']['content']), 1):
            toks.append(ch['message']['content'])
            if t % 4 == 0:  # a decision point: encode the partial rewrite and re-rank
                ck.append(enc.encode([s6.ckpt_texts(q, toks)[1][-1]])[0])
                prev, snap = snap, decide(t)
            scr.show(scr.add(toks[-1]), status_line(t, max(g['n_tokens'], t), A1, snap, prev, None), t)
        T = len(toks)
        scr.show([], status_line(T, T, A1, snap, prev, None), T, True)
        cs, texts = s6.ckpt_texts(q, toks)
        ckE = np.array(ck[:len(cs) - 1] + [enc.encode(texts[-1:])[0]]) if T else np.zeros((0, len(pf)))
        raw = ''.join(toks)
        w = s7.window(qid, rnd, T, pf, enc.encode(s6.qout_texts(pipe, q, raw)), ckE, cs, len(q.split()))
        w['s_drift'] = base['s_drift']
        wins.append(w)
        a0 = raw.strip()
    return wins


# ---------------- main ----------------
def run(pipe, ds, qid, B, speed, live_mode, quiet=False):
    m, cfgs, q = model(pipe, ds), configs(pipe, ds, B), questions(ds)[qid]
    qwins = s7.load_windows(pipe, ds, {qid})[0]
    for w in qwins:
        w['s_drift'] = s7.drift_scores(w['pf'], m['ridge'])
    gens = generations(pipe, ds, qid)
    assert [g['round'] for g in gens] == [w['round'] for w in qwins], qid
    res, snaps = score(qwins, cfgs, m, B)
    if quiet:
        return res, cfgs
    setup = live_setup() if live_mode else None
    print(col(1, f'TeleRAG lookahead prefetch, {"LIVE Llama 3.2 3B rewrite" if setup else "replay of a saved Llama 3.2 3B rewrite"}'))
    sp = pd.read_parquet(WORK / 'questions' / 'splits.parquet').set_index('qid')[f'split_{SPLIT}'][qid]
    print(f'Question  {qid} ({DS[ds]}, {NAMES[pipe]}, {sp} half of split seed {SPLIT})')
    words, line = clean(q).split(), '  "'
    for x in words:
        if len(line) + len(x) > WIDTH:
            print(line)
            line = '   '
        line += x + ' '
    print(line.rstrip() + '"')
    print(f'Budget    {B:g} GiB{" per round" if len(qwins) > 1 else ""} of the 60.1 GiB index. A cluster hits if it is in the final')
    print(f'          query\'s top {NPROBE} clusters. TeleRAG ranks by q-in (pre-rewrite query), fixed at')
    print(f'          token 0; Best ({cfgs["Best"]}) re-ranks every 4 tokens as the rewrite streams.')
    print(col(2, 'Status: clusters and GiB prefetched, hit rate vs the final query, +N = new picks'))
    if setup:
        try:
            qwins = live(setup, pipe, q, qid, gens, m, cfgs, B)
            res, _ = score(qwins, cfgs, m, B)
        except Exception as e:
            print(col(31, f'\nLive generation failed ({type(e).__name__}: {e}); replaying the saved rewrite.'[:100]))
            replay(qwins, gens, snaps, speed)
    else:
        replay(qwins, gens, snaps, speed)
    print()
    print(col(1, f'{"Predictor":<16}{"Clusters":>10}{"GiB used":>10}{"Hit rate":>10}'))
    for p in PREDS:
        n, used, h = res[p]
        print(f'{LABEL[p]:<16}{n:>10d}{used / GB:>10.2f}{100 * h:>9.1f}%')
    hits = {p: res[p][2] for p in PREDS}
    g = gap(hits)
    print(col(1, f'Best closes {100 * g:.0f}% of the gap to the oracle on this question.') if np.isfinite(g) else
          'Gap closed is undefined here: the oracle is within 1 point of TeleRAG.')
    means, sg = study(pipe, B)
    print(f'Study-wide, 3 datasets x 3 splits ({NAMES[pipe]}, {B:g} GiB): Best closes {100 * sg:.0f}% of the gap')
    print(f'  (hit rate: TeleRAG {100 * means["A1"]:.1f}%, Best {100 * means["Best"]:.1f}%, oracle {100 * means["A2a"]:.1f}%).')
    return res, cfgs


def selfcheck():
    """Replay hit rates must equal Stage 7's per-question rows in work/sim (same configs, budget, nprobe, seed)."""
    rng, n = np.random.default_rng(0), 0
    for pipe in NAMES:
        qs = [pick(pipe, DATASETS, 1.25)] + [pick(pipe, DATASETS, 1.25, rng) for _ in range(2)]
        for ds, qid in qs:
            sim = pd.concat([pd.read_parquet(WORK / 'sim' / f'{pipe}_{ds}_{x}.parquet', filters=[('qid', '==', qid), ('nprobe', '==', NPROBE)])
                             for x in ('indep', f'seed{SPLIT}')]).set_index(['config', 'budget_gb']).hit
            for B in s7.BUDGETS:
                res, cfgs = run(pipe, ds, qid, B, 1, False, quiet=True)
                for p in PREDS:
                    assert abs(res[p][2] - sim[cfgs[p], B]) < 1e-12, (pipe, qid, B, p, res[p][2], sim[cfgs[p], B])
                    n += 1
            out = io.StringIO()  # the projector: no line over 100 columns, no long dash
            with redirect_stdout(out):
                run(pipe, ds, qid, 1.25, 1e9, False)
            lines = out.getvalue().splitlines()
            assert max(map(len, lines)) <= 100 and not any(c in out.getvalue() for c in '\u2013\u2014'), (pipe, qid)
    print(f'demo selfcheck ok: {n} hit rates equal work/sim, transcripts fit 100 columns')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--pipeline', choices=list(NAMES), default='hyde')
    ap.add_argument('--dataset', choices=DATASETS, help='default: search all three')
    ap.add_argument('--qid', help='e.g. nq/test_494')
    ap.add_argument('--random', action='store_true', help='random seed-0 test question')
    ap.add_argument('--budget', type=float, choices=s7.BUDGETS, default=1.25, help='GiB')
    ap.add_argument('--speed', type=float, default=0.15, help="1 = Llama's logged speed")
    ap.add_argument('--live', action='store_true', help='regenerate with Ollama (falls back to replay)')
    ap.add_argument('--selfcheck', action='store_true')
    a = ap.parse_args()
    if a.selfcheck:
        return selfcheck()
    datasets = [a.dataset] if a.dataset else DATASETS
    if a.qid:
        qid = a.qid if '/' in a.qid else f'{a.dataset or "nq"}/{a.qid}'
        ds = qid.split('/')[0]
    else:
        ds, qid = pick(a.pipeline, datasets, a.budget, np.random.default_rng() if a.random else None)
    run(a.pipeline, ds, qid, a.budget, max(a.speed, 1e-3), a.live)


if __name__ == '__main__':
    main()
