"""Fetch TeleRAG's small published files: centroids, cluster sizes, and the topk-3 pipeline logs."""
from huggingface_hub import hf_hub_download

from common import TELERAG

R = 'lauyeeyu/TeleRAG-Dataset'
P = 'wiki_dpr/contriever-msmarco/index/IVF4096,FlatIP/IVF4096,FlatIP.'
fs = [P + 'centroids.pt', P + 'cluster_meta.pt']
for p, m in [('hyde', 'gpt-3.5-turbo'), ('llamaindex_subquestion', 'gpt-3.5-turbo'),
             ('iterretgen', 'gpt-3.5-turbo'), ('selfrag', 'selfrag-llama2-13B')]:
    fs += [f'rag_data/rag_output/{p}/{m}_{d}_topk_3_nprobe_256_sample_1024.jsonl' for d in ('nq', 'hotpotqa', 'triviaqa')]
for f in fs:
    if not (TELERAG / f).exists():
        hf_hub_download(R, f, repo_type='dataset', local_dir=str(TELERAG))
