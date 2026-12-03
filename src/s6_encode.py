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


def _clean(lines):
    out = []
    for l in lines:
        l = re.sub(r'^[\s\-\*•\d\.\)]+', '', l).strip().rstrip(',').strip().strip('"\'`').strip()
        if len(l) > 3 and not l.endswith(':') and l.lower() not in ('python', 'assistant'):
            out.append(l)
    return out


WH = r'(?:who|whom|whose|what|when|where|which|why|how|is|are|was|were|did|does|do|can|has|have)\b'


def _split(items):
    """Split 'q1, what q2, who q3' (several questions on one line) at a comma before a question word."""
    out = []
    for x in items:
        for y in re.split(r',\s*(?=["\'`]?\s*' + WH + ')', x, flags=re.I):
            y = y.strip().strip('[]"\'` ,').strip()
            if len(y) > 3:
                out.append(y)
    return out


def parse_subq(raw):
    """Python list first, then lines of a ``` block, then quoted strings after a '[' (a list cut off
    at the token cap; an unterminated last one counts), then `backtick` items, then plain lines."""
    s = raw.strip()
    m = re.search(r'\[.*\]', s, re.S)
    if m:
        try:
            v = [str(x).strip() for x in ast.literal_eval(m.group(0)) if str(x).strip()]
            if v:
                return v
        except (ValueError, SyntaxError):
            pass
    f = re.search(r'```[^\n]*\n(.*?)(?:```|$)', s, re.S)
    body = f.group(1) if f else s
    b = re.search(r'\[\s*"', body)
    if b:
        q = [x.strip() for x in re.findall(r'"([^"\n]+)"?', body[b.start():]) if x.strip() not in ('', ',')]
        if q:
            return q
    if f:
        q = _split(_clean(body.splitlines()))
        if q:
            return q
    q = []
    for x in re.findall(r'`([^`\n]{4,})`', s):  # `"a", "b"` holds several quoted items
        x = x.strip()
        q += [y.strip() for y in re.findall(r'"([^"\n]+)"', x) if y.strip(' ,')] if x.startswith('"') else [x]
    q = _split(q)
    if q:
        return q
    q = _split(_clean(s.splitlines()))
    return [l for l in q if l.endswith('?')] or q or [s]


def _test_parse_subq():  # one case per format seen in TeleRAG (GPT-3.5) and Llama outputs
    F = '`' * 3
    assert parse_subq('["a b c?", "d e f?"]') == ['a b c?', 'd e f?']
    assert parse_subq('["a b c?", "d e f') == ['a b c?', 'd e f']
    assert parse_subq(f"assistant\n\nHere is a list:\n\n{F}\nWho is Ann's son?\nWhat is X?\n{F}\n\nThese help.") == ["Who is Ann's son?", 'What is X?']
    assert parse_subq(f'Here:\n{F}python\n["Who is \\"Ducky\\"?", "Why?x"]\n{F}') == ['Who is "Ducky"?', 'Why?x']
    assert parse_subq('Here:\n\n`"Who is A?", "Who is B?"`, `What is C?`\n\nNote: "D" is a show.') == ['Who is A?', 'Who is B?', 'What is C?']
    assert parse_subq(f'Here:\n{F}\nhow many in s3, what is the date of s3, who is in it\n{F}') == ['how many in s3', 'what is the date of s3', 'who is in it']
    assert parse_subq('Here:\n\n`[who won A, when is A, what is the song, and when was it out?`') == ['who won A', 'when is A', 'what is the song, and when was it out?']



def prefetch_text(pipe, q, rnd=0, a0=''):
    """Iter-RetGen retrieval round r+1 uses q + answer of round r, so it prefetches from the previous query."""
    return q if pipe != 'iter' or rnd == 0 else q + ' ' + a0


def qout_texts(pipe, q, raw):
    text = raw.strip()
    if pipe == 'hyde':
        return [text or q]
    return parse_subq(raw) if pipe == 'subq' else [q + ' ' + text]


def items(pipe, ds):
    """One item per scored retrieval window: (key, prefetch text, q-out texts, question, tokens)."""
    qs = {json.loads(l)['qid']: json.loads(l)['question'] for l in open(WORK / 'questions' / f'{ds}.jsonl')}
    if pipe == 'selfrag':
        return [(f'{q}|0', qs[q], [qs[q]], qs[q], []) for q in qs]
    rows = read_jsonl(WORK / 'gen' / f'{pipe}_{ds}.jsonl')
    a0 = {r['qid']: r['output_text'].strip() for r in rows if pipe == 'iter' and r['round'] == 0}
    out = []
    for r in rows:
        q = qs[r['qid']]
        pf = prefetch_text(pipe, q, r['round'], a0.get(r['qid'], ''))
        out.append((f"{r['qid']}|{r['round']}", pf, qout_texts(pipe, q, r['output_text']), q, r['tokens']))
    return out


def ckpt_texts(q, toks):
    T = len(toks)
    cs = sorted(set(range(K, T, K)) | ({T} if T else set()))
    return cs, [q + ' ' + ''.join(toks[:c]).strip() for c in cs]


def main(pipes=('selfrag', 'iter', 'subq', 'hyde'), datasets=DATASETS, done=True):
    if is_done(STAGE):
        return
    _test_parse_subq()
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
