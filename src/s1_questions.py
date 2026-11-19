"""Stage 1: the 1,024 questions per dataset that TeleRAG's logs use, plus 50/50 splits for seeds 0, 1, 2."""
import json

import numpy as np
import pandas as pd

from common import DATASETS, LOG_FILES, WORK, atomic_write, is_done, mark_done, save_df, status, telerag_log

STAGE = 'questions'
if is_done(STAGE):
    raise SystemExit(0)

rows = []
for ds in DATASETS:
    logs = {p: telerag_log(p, ds) for p in LOG_FILES}
    ids = [x['id'] for x in logs['hyde']]
    for p, lg in logs.items():
        assert [x['id'] for x in lg] == ids, f'{p} {ds}: question order differs from hyde'
    recs = [{'qid': f"{ds}/{x['id']}", 'dataset': ds, 'question': x['question'], 'golden_answers': x['golden_answers']}
            for x in logs['hyde']]
    assert len(recs) == 1024 and len({r['qid'] for r in recs}) == 1024
    atomic_write(WORK / STAGE / f'{ds}.jsonl', lambda f: f.write(''.join(json.dumps(r) + '\n' for r in recs)), mode='w')
    rows += recs

df = pd.DataFrame({'qid': [r['qid'] for r in rows], 'dataset': [r['dataset'] for r in rows]})
for seed in (0, 1, 2):
    lab = np.empty(len(df), dtype=object)
    for ds in DATASETS:  # stratified: half of each dataset is train
        idx = np.flatnonzero(df.dataset.values == ds)
        perm = np.random.default_rng(seed).permutation(idx)
        lab[perm[:len(idx) // 2]] = 'train'
        lab[perm[len(idx) // 2:]] = 'test'
    df[f'split_{seed}'] = lab
save_df(WORK / STAGE / 'splits.parquet', df)
mark_done(STAGE, f'{len(df)} questions')
status(f'Stage 1 questions done: {len(df)} questions (1,024 per dataset), splits for seeds 0/1/2')
