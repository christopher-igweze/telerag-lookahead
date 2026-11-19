"""Resumable download (curl -C -) of TeleRAG's raw IVF4096,FlatIP vectors and row->passage ids.
huggingface_hub 2.x writes to a random temp name per run, so it cannot resume; curl can."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = 'https://huggingface.co/datasets/lauyeeyu/TeleRAG-Dataset/resolve/main/'
P = 'wiki_dpr/contriever-msmarco/index/IVF4096,FlatIP/IVF4096,FlatIP.'
SIZES = {'list_ids_tab.pt': 168123904, 'list_codes_tab.pt': 64559076734}
for n in sys.argv[1:] or list(SIZES):
    dst = ROOT / 'data' / 'telerag' / (P + n)
    part = dst.with_name(dst.name + '.part')
    if dst.exists() and dst.stat().st_size == SIZES[n]:
        continue
    for attempt in range(200):
        subprocess.run(['curl', '-sS', '-L', '-C', '-', '--retry', '10', '--retry-delay', '20', '-o', str(part), BASE + P + n])
        if part.exists() and part.stat().st_size == SIZES[n]:
            part.rename(dst)
            break
        print(f'{n}: attempt {attempt}, {part.stat().st_size if part.exists() else 0} bytes', flush=True)
    else:
        sys.exit(f'failed {n}')
    print(dst, flush=True)
