"""Stage 8: sanity checks before results, plus two measurements (CPU scan rate, prediction cost)."""
import json
import time

import numpy as np

from aggregate import per_seed
from common import DATASETS, WORK, Encoder, is_done, load_index, mark_done, save_json, status
from sim_core import ranked

STAGE = 'checks'
PIPES = ['hyde', 'subq', 'iter', 'selfrag']
TABLE1 = {'hyde': (73.1, 75.3, 73.1), 'subq': (63.2, 62.5, 61.6), 'iter': (83.8, 89.4, 86.1), 'selfrag': (100, 100, 100)}


def overlaps(C):
    """Check 1: top-256 overlap of the prefetch query and q-out, from our generations
    (Iter-RetGen: round 1 only, q vs q + a0, as Table 1 measures)."""
    out = {}
    for p in PIPES:
        for ds in DATASETS:
            v = []
            for f in sorted((WORK / 'encoded').glob(f'{p}_{ds}_*.npz')):
                z = np.load(f)
                for m, pf in zip(json.loads(str(z['meta'])), z['pf']):
                    if m['key'].endswith('|1'):
                        continue
                    a = ranked(pf @ C.T, 256)
                    qo = z['qout'][m['qout'][0]:m['qout'][1]]
                    v.append(np.mean([len(np.intersect1d(a, ranked(r @ C.T, 256))) / 256 for r in qo]))
            if v:
                out[f'{p}/{ds}'] = round(100 * float(np.mean(v)), 1)
    return out


def measure(C):
    """CPU scan rate (float32 inner products, as a CPU fallback search would do) and re-ranking cost."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400_000, 768), dtype=np.float32)  # 1.2 GB
    q = rng.standard_normal(768, dtype=np.float32)
    q @ X.T
    t = time.perf_counter()
    for _ in range(5):
        q @ X.T
    scan = 5 * X.nbytes / (time.perf_counter() - t)
    del X
    e = rng.standard_normal(768, dtype=np.float32)
    t = time.perf_counter()
    for _ in range(1000):
        np.argsort(-(e @ C.T), kind='stable')[:1024]
    rank_ms = (time.perf_counter() - t)
    enc = Encoder()
    text = 'who won the most gold medals in olympics ' + 'Michael Phelps won twenty three gold medals ' * 6
    enc.encode([text])
    t = time.perf_counter()
    for _ in range(50):
        enc.encode([text])
    enc_ms = (time.perf_counter() - t) / 50 * 1000
    return {'scan_bytes_per_s': scan, 'rerank_ms': rank_ms, 'encode_partial_ms': enc_ms, 'device': enc.dev}


def main():
    if is_done(STAGE):
        return
    C, _ = load_index()
    res = {'overlap': overlaps(C)}
    res['costs'] = measure(C)
    save_json(WORK / STAGE / 'costs.json', res['costs'])
    d = per_seed()  # test-split means per (pipeline, dataset, budget, nprobe, seed, predictor)
    m = d[d.nprobe == 256].groupby(['pipeline', 'dataset', 'budget_gb', 'predictor'])[['hit', 'byte_cov']].mean().reset_index()
    # 2: A1 falls as budget falls
    a1 = m[m.predictor == 'A1'].sort_values('budget_gb')
    res['a1_monotone'] = {f'{p}/{ds}': bool(np.all(np.diff(g.hit.values) >= -1e-9)) for (p, ds), g in a1.groupby(['pipeline', 'dataset'])}
    res['a1_by_budget'] = {f'{p}/{ds}': dict(zip(g.budget_gb, g.hit.round(4))) for (p, ds), g in a1.groupby(['pipeline', 'dataset'])}
    # 3: A3 and A6 gain on Self-RAG
    sr = m[m.pipeline == 'selfrag'].pivot_table(index=['dataset', 'budget_gb'], columns='predictor', values='hit')
    res['selfrag_gain_pts'] = {k: round(100 * float((sr[k] - sr['A1']).abs().max()), 2) for k in ('A3', 'A6')}
    # 4: oracles bound every predictor on their metric (cell means, all nprobe). The oracles get exactly B per
    # question; A7 (and Best with A7 on) moves budget between questions with mean B, so it is reported apart
    viol, realloc, excess = [], [], 0.0
    d['realloc'] = d.predictor.isin(['A7', 'A7_oracle_len']) | d.config.str.endswith('a7on')
    for key, g in d.groupby(['pipeline', 'dataset', 'budget_gb', 'nprobe', 'seed']):
        rl = dict(zip(g.predictor, g.realloc))
        g = g.set_index('predictor')
        for orc, met in (('A2a', 'hit'), ('A2b', 'byte_cov')):
            worse = g[met][g[met] > g.loc[orc, met] + 1e-3].drop([orc], errors='ignore')  # > 0.1 point
            for p, v in worse.items():
                if p not in ('A2a', 'A2b'):
                    msg = f'{key} {orc} < {p} on {met} ({g.loc[orc, met]:.4f} vs {v:.4f})'
                    if rl[p]:
                        realloc.append(msg)
                        excess = max(excess, v - g.loc[orc, met])
                    else:
                        viol.append(msg)
    res['oracle_violations'], res['oracle_exceeded_by_realloc'] = viol, realloc
    save_json(WORK / STAGE / 'checks.json', res)
    ov = ', '.join(f'{k} {v}' for k, v in res['overlap'].items())
    status(f'Check 1 overlap (ours, Llama) {ov}; Table 1 (GPT-3.5): {TABLE1}')
    status(f"Check 2 A1 monotone in budget: {sum(res['a1_monotone'].values())}/{len(res['a1_monotone'])} cells")
    status(f"Check 3 Self-RAG max |gain| vs A1 (points): {res['selfrag_gain_pts']}")
    status(f"Check 4 oracle violations by fixed-budget predictors: {len(viol)}" + (f' e.g. {viol[:3]}' if viol else '')
           + f"; budget-reallocating A7 / Best-with-A7 above an oracle in {len(realloc)} cells"
           + (f' (by at most {100 * excess:.2f} points)' if realloc else ''))
    status(f"Measured CPU scan rate {res['costs']['scan_bytes_per_s'] / 1e9:.1f} GB/s, re-rank {res['costs']['rerank_ms']:.3f} ms, "
           f"partial encode {res['costs']['encode_partial_ms']:.1f} ms on {res['costs']['device']}")
    mark_done(STAGE)


if __name__ == '__main__':
    main()
