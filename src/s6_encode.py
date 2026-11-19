"""Stage 6: encode, per generation, the prefetch query, the full q-out, and partial rewrites
q-in + " " + first c tokens at c = 4, 8, ... and c = T (k = 8, 16 are subsets of the k = 4 grid).
Batches of 64 generations -> work/encoded/{pipe}_{ds}_{b:03d}.npz"""
import ast
import json
import re

import numpy as np

from common import DATASETS, WORK, Encoder, atomic_write, is_done, mark_done, read_jsonl, status

STAGE = 'encoded'
BATCH, K = 64, 4


def parse_subq(raw):
    """Python list first, then quoted strings (an unterminated last one counts), then lines."""
    s = raw.strip()
    m = re.search(r'\[.*\]', s, re.S)
    if m:
        try:
            v = ast.literal_eval(m.group(0))
            v = [str(x).strip() for x in v if str(x).strip()]
            if v:
                return v
        except (ValueError, SyntaxError):
            pass
    q = re.findall(r'"([^"\n]+)"?', s) or re.findall(r"'([^'\n]{8,})'?", s)
    q = [x.strip() for x in q if x.strip() not in ('', ',')]
    if q:
        return q
    lines = [re.sub(r'^[\s\-\*\d\.\)\[\]]+', '', l).strip(' ",[]') for l in s.splitlines()]
    return [l for l in lines if len(l) > 3] or [s]


def items(pipe, ds):
    """One item per scored retrieval window: (key, prefetch text, q-out texts, question, tokens)."""
    qs = {json.loads(l)['qid']: json.loads(l)['question'] for l in open(WORK / 'questions' / f'{ds}.jsonl')}
    if pipe == 'selfrag':
        return [(f'{q}|0', qs[q], [qs[q]], qs[q], []) for q in qs]
    rows = read_jsonl(WORK / 'gen' / f'{pipe}_{ds}.jsonl')
    a0 = {r['qid']: r['output_text'].strip() for r in rows if pipe == 'iter' and r['round'] == 0}
    out = []
    for r in rows:
        q, text = qs[r['qid']], r['output_text'].strip()
        if pipe == 'hyde':
            pf, qout = q, [text or q]
        elif pipe == 'subq':
            pf, qout = q, parse_subq(r['output_text'])
        else:  # retrieval round r+1 uses q + answer of round r; prefetch from the previous retrieval query
            pf, qout = (q if r['round'] == 0 else q + ' ' + a0[r['qid']]), [q + ' ' + text]
        out.append((f"{r['qid']}|{r['round']}", pf, qout, q, r['tokens']))
    return out


def ckpt_texts(q, toks):
    T = len(toks)
    cs = sorted(set(range(K, T, K)) | ({T} if T else set()))
    return cs, [q + ' ' + ''.join(toks[:c]).strip() for c in cs]


def main(pipes=('selfrag', 'iter', 'subq', 'hyde'), datasets=DATASETS, done=True):
    if is_done(STAGE):
        return
    enc = Encoder()
    for pipe in pipes:
        for ds in datasets:
            its = items(pipe, ds)
            assert its, (pipe, ds)  # fewer than 1,024 only if generations were skipped (ground rule 8)
            for b in range(0, len(its), BATCH):
                f = WORK / STAGE / f'{pipe}_{ds}_{b // BATCH:03d}.npz'
                if f.exists():
                    continue
                meta, pf, qo, ck = [], [], [], []
                for key, p, qout, q, toks in its[b:b + BATCH]:
                    cs, ct = ckpt_texts(q, toks)
                    meta.append({'key': key, 'n_tokens': len(toks), 'ckpts': cs,
                                 'qout': [len(qo), len(qo) + len(qout)], 'ck': [len(ck), len(ck) + len(ct)],
                                 'qout_text': qout})
                    pf.append(p)
                    qo += qout
                    ck += ct
                E = enc.encode(pf + qo + ck)
                n1, n2 = len(pf), len(pf) + len(qo)
                atomic_write(f, lambda fh: np.savez(fh, meta=json.dumps(meta), pf=E[:n1], qout=E[n1:n2], ck=E[n2:]))
            print(f'encoded {pipe} {ds}: {len(its)} windows', flush=True)
    if not done:
        return
    mark_done(STAGE)
    status('Stage 6 encoding done (work/encoded/)')


if __name__ == '__main__':
    main()
