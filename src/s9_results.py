"""Stage 9: results/summary.csv (mean and 95% interval over the three split seeds) and four figures."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aggregate import per_seed
from common import RESULTS, WORK, is_done, mark_done, save_df, save_json, status

STAGE = 'results'
PIPES = ['hyde', 'subq', 'iter', 'selfrag']
NAMES = {'hyde': 'HyDE', 'subq': 'SubQuestion', 'iter': 'Iter-RetGen', 'selfrag': 'Self-RAG'}
T95 = 4.303  # t quantile, 2 degrees of freedom
# validated categorical slots 1 to 4 (dataviz reference palette), fixed order
COL = {'A1': '#2a78d6', 'Best': '#eb6834', 'A2a': '#1baf7a', 'A2b': '#eda100'}
LBL = {'A1': 'A1 TeleRAG', 'Best': 'Best', 'A2a': 'A2a count oracle', 'A2b': 'A2b byte oracle'}
STY = {'A1': '-', 'Best': '-', 'A2a': '--', 'A2b': ':'}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
PRED = ['A3', 'A4', 'A5', 'A6', 'A7', 'A7_oracle_len', 'Best']


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def add_derived(d, scan):
    d = d.copy()
    d['est_retrieval_ms'] = d.missed_bytes / scan * 1000
    key = ['pipeline', 'dataset', 'budget_gb', 'nprobe', 'seed']
    base = d[d.predictor == 'A1'].set_index(key)
    for met, orc in (('hit', 'A2a'), ('byte_cov', 'A2b')):
        o = d[d.predictor == orc].set_index(key)[met]
        a = base[met]
        idx = d.set_index(key).index
        den = (o.reindex(idx).values - a.reindex(idx).values)
        # undefined when the oracle is within 1 point of A1 (nothing left to close)
        d[f'gap_closed_{met}'] = np.where(den > 0.01, (d[met].values - a.reindex(idx).values) / np.where(den == 0, 1, den), np.nan)
    return d


def summarize(d):
    mets = ['hit', 'byte_cov', 'missed_bytes', 'est_retrieval_ms', 'gap_closed_hit', 'gap_closed_byte_cov']
    allds = d.groupby(['pipeline', 'budget_gb', 'nprobe', 'seed', 'predictor'])[mets].mean().reset_index().assign(dataset='all')
    x = pd.concat([d, allds]).melt(id_vars=['pipeline', 'dataset', 'budget_gb', 'nprobe', 'seed', 'predictor'], value_vars=mets, var_name='metric')
    g = x.groupby(['pipeline', 'dataset', 'budget_gb', 'nprobe', 'predictor', 'metric']).value
    s = pd.DataFrame({'mean': g.mean(), 'sd': g.std(ddof=1), 'n_seeds': g.count()}).reset_index()
    h = T95 * s.sd / np.sqrt(s.n_seeds)
    s['ci_low'], s['ci_high'] = s['mean'] - h, s['mean'] + h
    return s.drop(columns='sd')


def get(s, pipe, pred, met, nprobe=256, ds='all'):
    r = s[(s.pipeline == pipe) & (s.predictor == pred) & (s.metric == met) & (s.nprobe == nprobe) & (s.dataset == ds)].sort_values('budget_gb')
    return r.budget_gb.values, r['mean'].values, r.ci_low.values, r.ci_high.values


def fig_lines(s, met, ylabel, fname):
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, p in zip(axs, PIPES):
        for pred in ['A2a', 'A2b', 'Best', 'A1']:
            x, y, lo, hi = get(s, p, pred, met)
            if not len(x):
                continue
            ax.plot(x, 100 * y, STY[pred], color=COL[pred], lw=2, marker='o', ms=4, label=LBL[pred])
            ax.fill_between(x, 100 * lo, 100 * hi, color=COL[pred], alpha=0.12, lw=0)
        ax.set_title(NAMES[p], fontsize=10, color=INK, loc='left')
        ax.set_xlabel('Prefetch budget (GiB)', fontsize=8, color=INK2)
        ax.set_xticks([1.25, 2.5, 3, 7, 10])
        ax.set_xticklabels(['1.25', '2.5', '3', '7', '10'])
        style(ax)
    axs[0].set_ylabel(ylabel, fontsize=9, color=INK2)
    axs[0].set_ylim(0, 102)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(RESULTS / 'figures' / fname, dpi=150)
    plt.close(fig)


def fig_gap(s):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('div', ['#eb6834', '#f0efec', '#2a78d6'])
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
    budgets = [1.25, 2.5, 3.0, 7.0, 10.0]
    for ax, p in zip(axs, PIPES):
        preds = [q for q in PRED if len(get(s, p, q, 'gap_closed_hit')[0])]
        M = np.full((len(preds), len(budgets)), np.nan)
        for i, q in enumerate(preds):
            x, y, _, _ = get(s, p, q, 'gap_closed_hit')
            for b, v in zip(x, y):
                M[i, budgets.index(b)] = 100 * v
        ax.imshow(M, cmap=cmap, vmin=-100, vmax=100, aspect='auto')
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f'{M[i, j]:.0f}' if abs(M[i, j]) >= 0.5 else '0', ha='center', va='center', fontsize=7.5, color=INK)
        ax.set_xticks(range(len(budgets)))
        ax.set_xticklabels(['1.25', '2.5', '3', '7', '10'], fontsize=8, color=INK2)
        ax.set_yticks(range(len(preds)))
        ax.set_yticklabels([q.replace('_oracle_len', ' (oracle len)') for q in preds], fontsize=8, color=INK2)
        ax.set_xlabel('Prefetch budget (GiB)', fontsize=8, color=INK2)
        ax.set_title(NAMES[p], fontsize=10, color=INK, loc='left')
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle('Hit-rate gap closed vs A1, % of (count oracle - A1); blank where the oracle is within 1 point of A1; nprobe 256, mean of 3 datasets x 3 splits',
                 fontsize=9, color=INK2, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RESULTS / 'figures' / 'fig2_gap_closed.png', dpi=150)
    plt.close(fig)


def fig_k(s):
    ramp = ['#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#104281']  # sequential blue, budget small to large
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, p in zip(axs, PIPES):
        for b, c in zip([1.25, 2.5, 3.0, 7.0, 10.0], ramp):
            ys = []
            for k in (4, 8, 16):
                pred = 'A3' if k == 4 else f'A3_k{k}'
                r = s[(s.pipeline == p) & (s.predictor == pred) & (s.metric == 'hit') & (s.nprobe == 256) & (s.dataset == 'all') & (s.budget_gb == b)]
                a = s[(s.pipeline == p) & (s.predictor == 'A1') & (s.metric == 'hit') & (s.nprobe == 256) & (s.dataset == 'all') & (s.budget_gb == b)]
                ys.append(100 * (r['mean'].values[0] - a['mean'].values[0]) if len(r) and len(a) else np.nan)
            if not np.isfinite(ys).any():
                continue
            ax.plot([4, 8, 16], ys, '-', color=c, lw=2, marker='o', ms=4, label=f'{b:g} GiB')
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks([4, 8, 16])
        ax.set_xticklabels(['4', '8', '16'])
        ax.set_xlabel('Re-prediction interval k (tokens)', fontsize=8, color=INK2)
        ax.set_title(NAMES[p], fontsize=10, color=INK, loc='left')
        style(ax)
    axs[0].set_ylabel('A3 hit rate minus A1 (points)', fontsize=9, color=INK2)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.02), title=None)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(RESULTS / 'figures' / 'fig3_streaming_k.png', dpi=150)
    plt.close(fig)


def main():
    if is_done(STAGE):
        return
    costs = json.loads((WORK / 'checks' / 'costs.json').read_text())
    d, ch = per_seed(with_choices=True)
    d = add_derived(d, costs['scan_bytes_per_s'])
    s = summarize(d)
    save_df(RESULTS / 'summary.csv', s)
    save_df(RESULTS / 'per_seed.csv', d)
    save_df(RESULTS / 'chosen_configs.csv', ch)
    save_json(RESULTS / 'costs.json', costs)
    (RESULTS / 'figures').mkdir(parents=True, exist_ok=True)
    fig_lines(s, 'hit', 'Cluster hit rate (%)', 'fig1_hit_vs_budget.png')
    fig_gap(s)
    fig_k(s)
    fig_lines(s, 'byte_cov', 'Byte coverage (%)', 'fig4_byte_coverage.png')
    mark_done(STAGE)
    status(f'Stage 9 results: results/summary.csv ({len(s)} rows), 4 figures in results/figures/')


if __name__ == '__main__':
    main()
