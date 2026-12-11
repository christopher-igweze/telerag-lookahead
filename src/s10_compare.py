"""Stage 10: head-to-head comparison with TeleRAG's rule (A1) on speed and cost, at nprobe 256.

Reads results/summary.csv, results/costs.json and the logged generations; writes
results/telerag_comparison.csv (per pipeline and budget) and results/telerag_overhead.csv (per pipeline).
All times are estimates: nothing ran on a GPU (see REPORT.md, Limitations)."""
import json
import os
import time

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


def cpu_encode_ms():
    """Partial-rewrite encode time on the CPU, same text and loop as Stage 8's GPU measurement."""
    os.environ['ENC_DEVICE'] = 'cpu'
    from common import Encoder
    enc = Encoder()
    text = 'who won the most gold medals in olympics ' + 'Michael Phelps won twenty three gold medals ' * 6
    enc.encode([text])
    t = time.perf_counter()
    for _ in range(20):
        enc.encode([text])
    return (time.perf_counter() - t) / 20 * 1000


def overhead(costs, cpu_ms):
    """Per question: generation window (prefill plus decode, the time available to prefetch), prediction
    decisions, encoder calls, and the time Best spends on them beyond TeleRAG's rule."""
    rows = []
    for p in ['hyde', 'subq', 'iter']:
        q = {}
        for ds in DATASETS:
            for line in open(WORK / 'gen' / f'{p}_{ds}.jsonl'):
                r = json.loads(line)
                w = q.setdefault(r['qid'], [0.0, 0, 0])
                w[0] += r['t_end'] - r['t_start']
                w[1] += 1  # one prefetch-query encode and one ranking per window, as in TeleRAG
                w[2] += max(0, -(-r['n_tokens'] // K) - 1)  # checkpoints at 4, 8, ... below T
        d = pd.DataFrame(q.values(), columns=['window_s', 'a1_calls', 'extra_calls'])
        rows.append({'pipeline': p, 'questions': len(d), 'window_s': d.window_s.mean(),
                     'a1_calls': d.a1_calls.mean(), 'best_calls': (d.a1_calls + d.extra_calls).mean(),
                     'extra_calls': d.extra_calls.mean()})
    rows.append({'pipeline': 'selfrag', 'questions': 3072, 'window_s': float('nan'),
                 'a1_calls': 1.0, 'best_calls': 1.0, 'extra_calls': 0.0})  # q-out = q-in, no stream
    o = pd.DataFrame(rows)
    # each extra call is one partial-rewrite encode plus one re-rank
    o['extra_rerank_ms'] = o.extra_calls * costs['rerank_ms']
    o['extra_encode_gpu_ms'] = o.extra_calls * costs['encode_partial_ms']
    o['extra_encode_cpu_ms'] = o.extra_calls * cpu_ms
    o['gpu_share_of_window_pct'] = 100 * (o.extra_encode_gpu_ms + o.extra_rerank_ms) / (1000 * o.window_s)
    o['cpu_share_of_window_pct'] = 100 * (o.extra_encode_cpu_ms + o.extra_rerank_ms) / (1000 * o.window_s)
    o['cpu_encode_ms'] = cpu_ms
    return o


def main():
    s = pd.read_csv(RESULTS / 'summary.csv')
    costs = json.loads((RESULTS / 'costs.json').read_text())
    c = comparison(s)
    o = overhead(costs, cpu_encode_ms())
    # every pipeline, budget and predictor must be present, or the table in the paper has holes
    assert len(c) == len(PIPES) * len(BUDGETS) * len(PREDS) and not c.isna().any().any(), c
    assert (o.best_calls >= o.a1_calls).all()
    save_df(RESULTS / 'telerag_comparison.csv', c.round(3))
    save_df(RESULTS / 'telerag_overhead.csv', o.round(3))
    status(f'Stage 10 comparison: {len(c)} rows in results/telerag_comparison.csv, overhead in results/telerag_overhead.csv')


if __name__ == '__main__':
    main()
