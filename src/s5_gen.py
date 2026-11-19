"""Stage 5: streaming generation with Ollama, one fsync'd JSON line per finished generation.

usage: s5_gen.py {hyde|subq|iter0|iter1}
Prompts are TeleRAG's (FlashRAG) prompts taken verbatim from its logs; see DECISIONS.md 13.
"""
import json
import sys
import time

import ollama

from common import DATASETS, WORK, append_jsonl, atomic_write, is_done, mark_done, read_jsonl, save_json, status, telerag_log

MODEL = 'llama3.2:3b-instruct-q4_K_M'
OPTS = {'temperature': 0, 'seed': 0, 'num_predict': 256, 'num_ctx': 4096}
ITER_SYS = ('Answer the question based on the given document.Only give me the answer and do not output any other words.\n'
            'The following are given documents.\n\n')


def iter_prompt(question, docs):
    sys_msg = ITER_SYS + ''.join(f"Doc {i + 1} (Title: {d['contents']}) \n" for i, d in enumerate(docs))
    return [{'role': 'system', 'content': sys_msg}, {'role': 'user', 'content': f'Question: {question}'}]


def check_iter_template():
    """Our iter prompt builder must reproduce TeleRAG's logged prompts exactly."""
    for ds in DATASETS:
        for x in telerag_log('iter', ds)[:200]:
            o = x['output']
            for r in range(3):
                assert iter_prompt(x['question'], o[f'retrieval_result_iter_{r}']) == o[f'prompt_iter_{r}'], (ds, x['id'], r)


def prompts(pipe, ds):
    """Yield (qid, round, messages) in question order."""
    log = telerag_log({'hyde': 'hyde', 'subq': 'subq'}.get(pipe, 'iter'), ds)
    docs1 = None
    if pipe == 'iter1':
        docs1 = json.loads((WORK / 'retrieval' / f'iter1_{ds}.json').read_text())
    for x in log:
        qid, o = f"{ds}/{x['id']}", x['output']
        if pipe == 'hyde':
            yield qid, 0, o['hyde_prompt']
        elif pipe == 'subq':
            p = o['subquestion_prompt']
            yield qid, 0, p if isinstance(p, list) else [p]
        elif pipe == 'iter0':
            yield qid, 0, o['prompt_iter_0']  # round-0 docs depend only on the question
        else:
            yield qid, 1, iter_prompt(x['question'], docs1[qid]['docs'])


def generate(messages):
    t0 = time.time()
    toks, last = [], None
    for ch in ollama.chat(model=MODEL, messages=messages, stream=True, options=OPTS):
        piece = ch['message']['content']
        if piece:
            toks.append(piece)
        last = ch
    return {'output_text': ''.join(toks), 'tokens': toks, 'n_tokens': len(toks), 't_start': t0, 't_end': time.time(),
            'eval_count': last.get('eval_count'), 'prompt_eval_count': last.get('prompt_eval_count'),
            'done_reason': last.get('done_reason')}


def main(pipe):
    stage = f'gen_{pipe}'
    if is_done(stage):
        return
    if pipe.startswith('iter'):
        check_iter_template()
    out_pipe = 'iter' if pipe.startswith('iter') else pipe
    for ds in DATASETS:
        path = WORK / 'gen' / f'{out_pipe}_{ds}.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        rnd = 1 if pipe == 'iter1' else 0
        have = {r['qid'] for r in read_jsonl(path) if r['round'] == rnd}
        todo = [p for p in prompts(pipe, ds) if p[0] not in have]
        if not todo:
            continue
        # drop a possibly truncated last line before appending
        good = [r for r in read_jsonl(path)]
        atomic_write(path, lambda f: f.write(''.join(json.dumps(r) + '\n' for r in good)), mode='w')
        save_json(WORK / 'prompts' / f'{pipe}_{ds}_example.json', todo[0][2])
        t_start, done = time.time(), 0
        with open(path, 'a') as f:
            for qid, r, msgs in todo:
                for attempt in range(3):
                    try:
                        g = generate(msgs)
                        break
                    except Exception as e:
                        print(f'{qid} attempt {attempt}: {e}', flush=True)
                        time.sleep(5)
                else:
                    status(f'SKIPPED {pipe} {qid} after 3 failures')
                    with open(WORK.parent / 'DECISIONS.md', 'a') as d:
                        d.write(f'| auto | {time.strftime("%Y-%m-%d")} | {pipe} {qid} failed 3 times | skipped | ground rule 8 |\n')
                    continue
                append_jsonl(f, {'qid': qid, 'dataset': ds, 'pipeline': out_pipe, 'round': r, 'prompt': msgs, **g})
                done += 1
                if done % 64 == 0:
                    el = time.time() - t_start
                    print(f'{pipe} {ds}: {len(have) + done}/1024, {el / done:.2f} s/gen', flush=True)
        status(f'Stage 5 {pipe} {ds}: {len(read_jsonl(path))} lines in {path.name}, {(time.time() - t_start) / 3600:.2f} h')
    mark_done(stage)


if __name__ == '__main__':
    main(sys.argv[1])
