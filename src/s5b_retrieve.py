"""Stage 5b: exact IVF4096 FlatIP top-3 retrieval (nprobe 256) for every Iter-RetGen round-1 query
q + " " + a0, using TeleRAG's raw vectors. One pass over clusters with checkpoints; see DECISIONS.md 11, 12."""
import csv
import json
import subprocess
import sys

import numpy as np
import torch

from common import DATASETS, DATA, IDX, ROOT, WORK, Encoder, is_done, load_index, mark_done, read_jsonl, save_json, status, telerag_log

STAGE = 'retrieval'
NPROBE, TOPK = 256, 3
CODES, IDS = IDX / 'IVF4096,FlatIP.list_codes_tab.pt', IDX / 'IVF4096,FlatIP.list_ids_tab.pt'
PSGS_URL = 'https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz'
PSGS = DATA / 'psgs_w100.tsv.gz'
PSGS_SIZE = 4694541059
D = WORK / STAGE
if is_done(STAGE):
    raise SystemExit(0)
assert is_done('gen_iter0'), 'needs Iter-RetGen a0 generations'

# ---- queries ----
qids, queries, theirs = [], [], []
for ds in DATASETS:
    a0 = {r['qid']: r['output_text'].strip() for r in read_jsonl(WORK / 'gen' / f'iter_{ds}.jsonl') if r['round'] == 0}
    for x in telerag_log('iter', ds):
        qid = f"{ds}/{x['id']}"
        if qid in a0:
            qids.append(qid)
            queries.append(x['question'] + ' ' + a0[qid])
            theirs.append(x['output'])
C, _ = load_index()
meta = np.load(WORK / 'index' / 'cluster_meta.npy')

pass_out = D / '_pass_result.npz'
if not pass_out.exists():
    qf = D / '_queries.npy'
    if not qf.exists():
        from common import save_npy
        save_npy(qf, Encoder().encode(queries))
    Q = np.load(qf)
    probe = np.argsort(-(Q @ C.T), axis=1)[:, :NPROBE]
    inv = [[] for _ in range(len(C))]
    for qi, row in enumerate(probe):
        for c in row:
            inv[c].append(qi)

    subprocess.run([sys.executable, str(ROOT / 'src' / 'dl_vectors.py')], check=True, cwd=ROOT)  # resumes or no-ops
    codes = torch.load(CODES, mmap=True, weights_only=True)
    assert codes.shape == (meta[-1, 1], 768), codes.shape

    ck = D / '_pass_ckpt.npz'
    if ck.exists():
        z = np.load(ck)
        start, topS, topI = int(z['next_c']), z['topS'], z['topI']
    else:
        start, topS, topI = 0, np.full((len(Q), TOPK), -np.inf, np.float32), np.full((len(Q), TOPK), -1, np.int64)
    from common import atomic_write
    for c in range(start, len(C)):
        qs = np.array(inv[c], dtype=np.int64)
        if len(qs):
            s, e = meta[c]
            X = codes[s:e].numpy()
            S = Q[qs] @ X.T
            k = min(TOPK, S.shape[1])
            part = np.argpartition(-S, k - 1, axis=1)[:, :k]
            cs = np.concatenate([topS[qs], np.take_along_axis(S, part, 1)], 1)
            ci = np.concatenate([topI[qs], part + s], 1)
            o = np.argsort(-cs, axis=1, kind='stable')[:, :TOPK]
            topS[qs], topI[qs] = np.take_along_axis(cs, o, 1), np.take_along_axis(ci, o, 1)
        if (c + 1) % 256 == 0 or c == len(C) - 1:
            atomic_write(ck, lambda f: np.savez(f, next_c=c + 1, topS=topS, topI=topI))
            print(f'pass: cluster {c + 1}/4096', flush=True)
    rows = topI
    pid = torch.load(IDS, weights_only=True).numpy()[rows]
    atomic_write(pass_out, lambda f: np.savez(f, rows=rows, scores=topS, ids=pid))
    del codes
    CODES.unlink()  # 64.5 GB, no longer needed
    status('Stage 5b exact pass done; deleted list_codes_tab.pt')

z = np.load(pass_out)
mine = z['ids']  # faiss ids stored in TeleRAG's index

# ---- passage text: stream DPR psgs_w100 once, keep only what we need ----
texts_f = D / '_texts.json'
if not texts_f.exists():
    want = {int(i) for i in mine.ravel()}
    for o in theirs:  # also their ids, to learn the id offset and text format
        for d in o['retrieval_result_iter_1']:
            want |= {int(d['id']), int(d['id']) + 1}
    if not (PSGS.exists() and PSGS.stat().st_size == PSGS_SIZE):  # prefetched: no network needed here
        subprocess.run(['curl', '-sS', '-L', '-C', '-', '--retry', '20', '-o', str(PSGS), PSGS_URL], check=True)
    import gzip
    got = {}
    csv.field_size_limit(10 ** 8)
    with gzip.open(PSGS, 'rt', newline='') as f:
        rd = csv.reader(f, delimiter='\t')
        next(rd)
        for r in rd:
            i = int(r[0])
            if i in want:
                got[i] = {'text': r[1], 'title': r[2]}
    save_json(texts_f, {str(k): v for k, v in got.items()})
    PSGS.unlink()
texts = {int(k): v for k, v in json.loads(texts_f.read_text()).items()}

# id offset: TeleRAG 'contents' must equal psgs text at id + off
off_hits = {off: np.mean([texts.get(int(d['id']) + off, {}).get('text') == d['contents']
                          for o in theirs[:300] for d in o['retrieval_result_iter_1']]) for off in (0, 1)}
off = max(off_hits, key=off_hits.get)
assert off_hits[off] > 0.95, off_hits
# faiss ids in the index use the same numbering as the ids in TeleRAG's logs
same_q = [i for i, o in enumerate(theirs) if o['retrieval_query_iter_1'] == queries[i]]
agree = np.mean([[int(d['id']) for d in theirs[i]['retrieval_result_iter_1']] == [int(v) for v in mine[i]] for i in same_q])

out = {ds: {} for ds in DATASETS}
for i, qid in enumerate(qids):
    out[qid.split('/')[0]][qid] = {'query': queries[i],
                                   'docs': [{'id': str(int(v)), 'contents': texts[int(v) + off]['text']} for v in mine[i]]}
for ds in DATASETS:
    save_json(D / f'iter1_{ds}.json', out[ds])
msg = (f'{len(qids)} queries; id offset to psgs = {off} (text match {off_hits[off]:.3f}); '
       f'{len(same_q)} queries identical to TeleRAG round 1, top-3 ids agree on {agree:.3f} of them')
mark_done(STAGE, msg)
status(f'Stage 5b retrieval done: {msg}')
