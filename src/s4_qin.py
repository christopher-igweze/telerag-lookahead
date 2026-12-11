"""Stage 4: encode every q-in (the question) with Contriever. Embeddings, not probes, so the simulator can mix q-in with partial rewrites."""
import json

import numpy as np

from common import DATASETS, WORK, Encoder, is_done, mark_done, save_npy, status

STAGE = 'probe'
if is_done(STAGE):
    raise SystemExit(0)
enc = None
for ds in DATASETS:
    f = WORK / STAGE / f'qin_{ds}.npy'
    if f.exists():
        continue
    enc = enc or Encoder()
    qs = [json.loads(l)['question'] for l in open(WORK / 'questions' / f'{ds}.jsonl')]
    e = enc.encode(qs)
    assert e.shape == (1024, 768) and np.isfinite(e).all()
    save_npy(f, e.astype(np.float32))
mark_done(STAGE)
status('Stage 4 q-in encoded: 3 x 1,024 embeddings in work/probe/')
