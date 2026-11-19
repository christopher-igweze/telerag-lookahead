"""Shared paths, crash-safe writers, TeleRAG data access, and the Contriever encoder."""
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS, LOGS = ROOT / 'data', ROOT / 'results', ROOT / 'logs'
WORK = Path(os.environ.get('STUDY_WORK', ROOT / 'work'))  # override only for tests
TELERAG = DATA / 'telerag'
RAG_OUT = TELERAG / 'rag_data' / 'rag_output'
IDX = TELERAG / 'wiki_dpr' / 'contriever-msmarco' / 'index' / 'IVF4096,FlatIP'
DATASETS = ['nq', 'hotpotqa', 'triviaqa']
GB = 1024 ** 3
DIM = 768
SEED = 0

# TeleRAG log file per pipeline (topk 3 is what the hit-rate script uses)
LOG_FILES = {
    'hyde': 'hyde/gpt-3.5-turbo_{ds}_topk_3_nprobe_256_sample_1024.jsonl',
    'subq': 'llamaindex_subquestion/gpt-3.5-turbo_{ds}_topk_3_nprobe_256_sample_1024.jsonl',
    'iter': 'iterretgen/gpt-3.5-turbo_{ds}_topk_3_nprobe_256_sample_1024.jsonl',
    'selfrag': 'selfrag/selfrag-llama2-13B_{ds}_topk_3_nprobe_256_sample_1024.jsonl',
}


def telerag_log(pipe, ds):
    with open(RAG_OUT / LOG_FILES[pipe].format(ds=ds)) as f:
        return json.load(f)  # files are .jsonl by name but hold one JSON list


# ---------- crash-safe output ----------
def atomic_write(path, write_fn, mode='wb'):
    """Write to path.tmp, fsync, then rename. A file under its final name is complete."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, mode) as f:
        write_fn(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_npy(path, arr):
    atomic_write(path, lambda f: np.save(f, arr))


def save_json(path, obj):
    atomic_write(path, lambda f: json.dump(obj, f, indent=1), mode='w')


def save_df(path, df):
    if str(path).endswith('.csv'):
        atomic_write(path, lambda f: df.to_csv(f, index=False), mode='w')
    else:
        atomic_write(path, lambda f: df.to_parquet(f, index=False))


def is_done(stage):
    return (WORK / stage / '_DONE').exists()


def mark_done(stage, note=''):
    atomic_write(WORK / stage / '_DONE', lambda f: f.write(f'{time.ctime()} {note}\n'), mode='w')


def read_jsonl(path):
    """Read an append log, ignoring a truncated last line."""
    rows = []
    if not Path(path).exists():
        return rows
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def append_jsonl(f, row):
    f.write(json.dumps(row) + '\n')
    f.flush()
    os.fsync(f.fileno())


def status(msg):
    """Append a timestamped line to the log section of STATUS.md."""
    with open(ROOT / 'STATUS.md', 'a') as f:
        f.write(f'- {time.strftime("%Y-%m-%d %H:%M")} {msg}\n')
    print(msg, flush=True)


# ---------- index ----------
def load_index():
    """Centroids (4096 x 768 float32) and cluster sizes in bytes (int64)."""
    c = np.load(WORK / 'index' / 'centroids.npy')
    b = np.load(WORK / 'index' / 'cluster_bytes.npy')
    return c, b


# ---------- encoder ----------
class Encoder:
    """Contriever as TeleRAG uses it: mean of last_hidden_state, raw inner product.

    Batched calls use an attention-masked mean, which equals encoding each text alone
    (the repo encodes single strings, so padding never enters its mean).
    """

    def __init__(self, name='facebook/contriever-msmarco'):
        import torch
        from transformers import AutoTokenizer, BertModel
        self.torch = torch
        self.dev = os.environ.get('ENC_DEVICE') or ('mps' if torch.backends.mps.is_available() else 'cpu')
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = BertModel.from_pretrained(name).to(self.dev).eval()

    def encode(self, texts, bs=64, padded_mean=False):
        """padded_mean=True replicates the repo's batch quirk (mean includes padding)."""
        torch = self.torch
        out = []
        # masked mean makes batch composition irrelevant, so batch similar lengths to cut padding
        order = np.arange(len(texts)) if padded_mean else np.argsort([len(t) for t in texts], kind='stable')
        texts = [texts[i] for i in order]
        with torch.inference_mode():
            for i in range(0, len(texts), bs):
                t = self.tok(texts[i:i + bs], padding=True, truncation=True, return_tensors='pt').to(self.dev)
                h = self.model(**t).last_hidden_state
                if padded_mean:
                    e = h.mean(dim=1)
                else:
                    m = t['attention_mask'].unsqueeze(-1).to(h.dtype)
                    e = (h * m).sum(1) / m.sum(1)
                out.append(e.float().cpu().numpy())
        if not out:
            return np.zeros((0, DIM), np.float32)
        E = np.empty((len(texts), DIM), np.float32)
        E[order] = np.concatenate(out)
        return E
