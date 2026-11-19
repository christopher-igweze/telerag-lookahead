"""Prefetch simulation primitives shared by the reproduction (Stage 3) and the study (Stage 7).

Conventions follow TeleRAG's ragacc/index.py and calculate_hit_rate.py (see DECISIONS.md 7 to 10).
"""
import numpy as np

from common import DIM, GB

ROW_BYTES = 4 * DIM
A1_DEPTH = 1024      # prefetch_batch default nprobe
VM_CAP_GB = 10.0     # --vm-size in the 4090 hit-rate script


def budget_bytes(gb):
    """Repo converts GB to whole rows: int(budget * 2^30 / (4 * 768))."""
    return int(gb * GB / ROW_BYTES) * ROW_BYTES


def ranked(scores, depth=None):
    """Cluster ids by descending score (stable, like torch.argsort(-x) on distinct values)."""
    o = np.argsort(-scores, kind='stable')
    return o if depth is None else o[:depth]


def greedy_fill(order, nbytes, budget, cached, used_total, cap=None):
    """TeleRAG prefetch_batch for batch 1: walk `order`, skip cached, skip any cluster that does
    not fit the round budget or the cumulative cap, keep going. Mutates `cached` (bool array).
    Returns (bytes added this round, new used_total)."""
    cap = budget_bytes(VM_CAP_GB) if cap is None else cap
    spent = 0
    for c in order:
        if cached[c]:
            continue
        b = nbytes[c]
        if used_total + b > cap or spent + b > budget:
            continue
        cached[c] = True
        spent += b
        used_total += b
    return spent, used_total


def target_weights(qout_scores, nbytes, nprobe):
    """Per-cluster weights for one retrieval round with one or more q-out rows.

    hit rate = sum(w_hit[cached]); byte coverage = sum(w_byte[cached]).
    Multiple rows (sub-questions) are averaged like get_cluster_hit_rate does."""
    qout_scores = np.atleast_2d(qout_scores)
    n = len(qout_scores)
    w_hit = np.zeros(len(nbytes))
    w_byte = np.zeros(len(nbytes))
    for s in qout_scores:
        top = ranked(s, nprobe)
        w_hit[top] += 1.0 / (n * nprobe)
        w_byte[top] += nbytes[top] / (n * nbytes[top].sum())
    return w_hit, w_byte


def _selftest():
    nb = np.array([3, 5, 2, 9, 1]) * ROW_BYTES
    cached = np.zeros(5, bool)
    spent, used = greedy_fill(np.array([3, 1, 0, 2, 4]), nb, 6 * ROW_BYTES, cached, 0)
    # 3 (9) does not fit, 1 (5) fits, 0 (3) does not fit, 2 (2) does not fit, 4 (1) fits
    assert cached.tolist() == [False, True, False, False, True] and spent == 6 * ROW_BYTES, cached
    w_hit, w_byte = target_weights(np.array([[5, 4, 3, 2, 1], [1, 2, 3, 4, 5.]]), nb, 2)
    assert abs(w_hit.sum() - 1) < 1e-12 and abs(w_byte.sum() - 1) < 1e-12
    assert abs(w_hit[0] - 0.25) < 1e-12 and abs(w_hit[2]) < 1e-12


if __name__ == '__main__':
    _selftest()
    print('sim_core selftest ok')
