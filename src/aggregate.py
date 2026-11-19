"""Turn work/sim rows into per-seed test means, picking every hyperparameter on the train half
(train hit rate at nprobe 256, per pipeline, dataset, budget and seed; DECISIONS.md 25)."""
import re

import pandas as pd

from common import DATASETS, WORK

PIPES = ['hyde', 'subq', 'iter', 'selfrag']
METRICS = ['hit', 'byte_cov', 'missed_bytes']
# predictor family -> regex over config names; a family with several configs is tuned on train
FAMILIES = {'A1': r'A1$', 'A2a': r'A2a$', 'A2b': r'A2b$', 'A3_k4': r'A3_a[\d.]+_k4$', 'A3_k8': r'A3_a[\d.]+_k8$',
            'A3_k16': r'A3_a[\d.]+_k16$', 'A4': r'A4$', 'A5': r'A5_l', 'A6': r'A6$', 'A7': r'A7$',
            'A7_oracle_len': r'A7_oracle_len$', 'Best': r'Best_'}


def per_seed(with_choices=False):
    splits = pd.read_parquet(WORK / 'questions' / 'splits.parquet')
    out, choices = [], []
    for p in PIPES:
        for ds in DATASETS:
            if not (WORK / 'sim' / f'{p}_{ds}_seed2.parquet').exists():
                continue
            ind = pd.read_parquet(WORK / 'sim' / f'{p}_{ds}_indep.parquet')
            for s in (0, 1, 2):
                d = pd.concat([ind, pd.read_parquet(WORK / 'sim' / f'{p}_{ds}_seed{s}.parquet')])
                d['train'] = d.qid.map(dict(zip(splits.qid, splits[f'split_{s}'] == 'train')))
                g = d.groupby(['train', 'config', 'budget_gb', 'nprobe'])[METRICS].mean().reset_index()
                tr = g[g.train & (g.nprobe == 256)]
                te = g[~g.train]
                for fam, rx in FAMILIES.items():
                    cfgs = [c for c in tr.config.unique() if re.match(rx, c)]
                    if not cfgs:
                        continue
                    for B in sorted(g.budget_gb.unique()):
                        t = tr[(tr.budget_gb == B) & tr.config.isin(cfgs)]
                        best = t.sort_values(['hit', 'config'], ascending=[False, True]).config.iloc[0]
                        choices.append({'pipeline': p, 'dataset': ds, 'seed': s, 'budget_gb': B, 'predictor': fam, 'config': best})
                        r = te[(te.budget_gb == B) & (te.config == best)].assign(pipeline=p, dataset=ds, seed=s, predictor=fam)
                        out.append(r)
    d = pd.concat(out, ignore_index=True)[['pipeline', 'dataset', 'budget_gb', 'nprobe', 'seed', 'predictor', 'config'] + METRICS]
    d.loc[d.predictor == 'A3_k4', 'predictor'] = 'A3'  # main streaming predictor is k = 4
    return (d, pd.DataFrame(choices)) if with_choices else d
