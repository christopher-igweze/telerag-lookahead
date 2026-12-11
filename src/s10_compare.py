"""Stage 10: head-to-head comparison with TeleRAG's rule (A1) on speed and cost, at nprobe 256.

Reads results/summary.csv, results/costs.json and the logged generations; writes
results/telerag_comparison.csv (per pipeline and budget) and results/telerag_overhead.csv (per pipeline).
All times are estimates: nothing ran on a GPU (see REPORT.md, Comparison with TeleRAG)."""
import json

import pandas as pd

from common import DATASETS, GB, RESULTS, WORK, save_df, status

PIPES = ['hyde', 'subq', 'iter', 'selfrag']
BUDGETS = [1.25, 2.5, 7.0]
PREDS = ['A1', 'Best', 'A2a']
K = 4  # Best re-encodes the partial rewrite every 4 tokens (A3 schedule)


def comparison(s):
    s = s[(s.dataset == 'all') & (s.nprobe == 256) & s.budget_gb.isin(BUDGETS) & s.predictor.isin(PREDS)]
    t = s.pivot_table(index=['pipeline', 'budget_gb', 'predictor'], columns='metric', values='mean').reset_index()
    t['hit_pct'] = 100 * t.hit
    t['byte_cov_pct'] = 100 * t.byte_cov
    t['missed_gib'] = t.missed_bytes / GB
    return t[['pipeline', 'budget_gb', 'predictor', 'hit_pct', 'byte_cov_pct', 'missed_gib', 'est_retrieval_ms']]


def overhead(encode_ms):
    """Per question: generation window (prefill plus decode, the time available to prefetch) and encoder calls."""
    rows = []
    for p in ['hyde', 'subq', 'iter']:
        q = {}
        for ds in DATASETS:
            for line in open(WORK / 'gen' / f'{p}_{ds}.jsonl'):
                r = json.loads(line)
                w = q.setdefault(r['qid'], [0.0, 0, 0])
                w[0] += r['t_end'] - r['t_start']
                w[1] += 1  # one prefetch-query encode per window, as in TeleRAG
                w[2] += max(0, -(-r['n_tokens'] // K) - 1)  # checkpoints at 4, 8, ... below T
        d = pd.DataFrame(q.values(), columns=['window_s', 'a1_encodes', 'extra_encodes'])
        rows.append({'pipeline': p, 'questions': len(d), 'window_s': d.window_s.mean(),
                     'a1_encodes': d.a1_encodes.mean(), 'best_encodes': (d.a1_encodes + d.extra_encodes).mean(),
                     'best_extra_encoder_ms': d.extra_encodes.mean() * encode_ms})
    rows.append({'pipeline': 'selfrag', 'questions': 3072, 'window_s': float('nan'),
                 'a1_encodes': 1.0, 'best_encodes': 1.0, 'best_extra_encoder_ms': 0.0})  # q-out = q-in, no stream
    return pd.DataFrame(rows)


def main():
    s = pd.read_csv(RESULTS / 'summary.csv')
    costs = json.loads((RESULTS / 'costs.json').read_text())
    c = comparison(s)
    o = overhead(costs['encode_partial_ms'])
    # every pipeline, budget and predictor must be present, or the table in the paper has holes
    assert len(c) == len(PIPES) * len(BUDGETS) * len(PREDS) and not c.isna().any().any(), c
    assert (o.best_encodes >= o.a1_encodes).all()
    save_df(RESULTS / 'telerag_comparison.csv', c.round(3))
    save_df(RESULTS / 'telerag_overhead.csv', o.round(3))
    status(f'Stage 10 comparison: {len(c)} rows in results/telerag_comparison.csv, overhead in results/telerag_overhead.csv')


if __name__ == '__main__':
    main()
