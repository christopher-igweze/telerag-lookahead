"""Stage 3: reproduce TeleRAG Table 1 (q-in/q-out cluster overlap) and Table 3 (A1 hit rate) from
TeleRAG's own logs, with the repo's conventions. Gate for the generation stages."""
import json

import numpy as np

from common import DATASETS, ROOT, WORK, Encoder, is_done, load_index, mark_done, save_json, status, telerag_log
from sim_core import A1_DEPTH, budget_bytes, greedy_fill, ranked, target_weights

STAGE = 'repro'
NPROBE = 256
REPO_PIPE = {'hyde': 'linear', 'subq': 'parallel', 'iter': 'iterretgen', 'selfrag': 'selfrag'}
if is_done(STAGE):
    raise SystemExit(0)

# budgets straight from the repo (rtx4090, budget_type small, as the 3B hit-rate script uses);
# loaded as a plain file because ragacc/__init__ imports CUDA code
_ns = {}
exec((ROOT / 'ext/TeleRAG/ragacc/pipeline_budgets.py').read_text(), _ns)
PREFETCH_BUDGET_DICT_SMALL = _ns['PREFETCH_BUDGET_DICT_SMALL']

C, NB = load_index()
enc = Encoder()


def emb1(text):
    return enc.encode([text])[0]


def overlap(a, b):
    return len(np.intersect1d(ranked(a @ C.T, NPROBE), ranked(b @ C.T, NPROBE))) / NPROBE


def run(ds, pipe):
    B = budget_bytes(PREFETCH_BUDGET_DICT_SMALL[ds]['rtx4090'][REPO_PIPE[pipe]])
    hits, ovl = [], []
    for x in telerag_log(pipe, ds):
        q, out = x['question'], x['output']
        cached = np.zeros(len(NB), bool)
        if pipe == 'iter':  # rounds (prefetch, retrieval); round 0 has no prefetch and scores 0
            rq = [out[f'retrieval_query_iter_{i}'] for i in range(3) if f'retrieval_query_iter_{i}' in out]
            rounds = [(None if i == 0 else rq[i - 1], rq[i]) for i in range(len(rq))]
        elif pipe == 'selfrag':
            if not out.get('retrieval_flag'):
                continue
            rounds = [(q, q)]
        else:
            rounds = [(q, out['hyde_gen_query'] if pipe == 'hyde' else out['retrieval_queries'])]
        used, rh = 0, []
        for pf, rt in rounds:
            if pf is not None:
                pe = emb1(pf)
                _, used = greedy_fill(ranked(pe @ C.T, A1_DEPTH), NB, B, cached, used)
            # sub-questions go through the encoder as one padded batch, exactly like the repo
            re = enc.encode(rt, bs=len(rt), padded_mean=True) if isinstance(rt, list) else emb1(rt)[None]
            w, _ = target_weights(re @ C.T, NB, NPROBE)
            rh.append(w[cached].sum())
            if pf is not None:
                ovl.append(np.mean([overlap(pe, r) for r in re]))
        hits.append(np.mean(rh))
    return {'budget_gb': B / 2**30, 'n': len(hits), 'hit_rate': float(np.mean(hits)), 'overlap': float(np.mean(ovl))}


res = {}
for ds in DATASETS:
    f = WORK / STAGE / f'{ds}.json'
    if f.exists():
        res[ds] = json.loads(f.read_text())
        continue
    res[ds] = {p: run(ds, p) for p in REPO_PIPE}
    save_json(f, res[ds])
    status(f'Stage 3 repro {ds}: ' + ', '.join(f"{p} hit {r['hit_rate']:.3f} @ {r['budget_gb']:g} GB, overlap {r['overlap']:.3f}"
                                               for p, r in res[ds].items()))
mark_done(STAGE)
