"""Resumable download (curl -C -) of TeleRAG's raw IVF4096,FlatIP vectors and row->passage ids.
huggingface_hub 2.x writes to a random temp name per run, so it cannot resume; curl can."""
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = 'https://huggingface.co/datasets/lauyeeyu/TeleRAG-Dataset/resolve/main/'
P = 'wiki_dpr/contriever-msmarco/index/IVF4096,FlatIP/IVF4096,FlatIP.'
# never let two curls append to the same .part: wait for any other instance, then hold a lock
while len(subprocess.run(['pgrep', '-f', 'dl_vectors.py'], capture_output=True, text=True).stdout.split()) > 1:
    time.sleep(60)
_lock = open(Path(__file__).with_name('.dl_vectors.lock'), 'w')
fcntl.flock(_lock, fcntl.LOCK_EX)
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
