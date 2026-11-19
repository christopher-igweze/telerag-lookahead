"""Stage 0: record the machine in STATUS.md and check disk (see DECISIONS.md 2 for why 30 GB is not the bar)."""
import platform
import shutil
import subprocess
import sys

from common import ROOT, is_done, mark_done, status

STAGE = 'preflight'
if is_done(STAGE):
    raise SystemExit(0)
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
free = shutil.disk_usage(ROOT).free / 1e9
info = (f'macOS {platform.mac_ver()[0]}, {sh("sysctl -n machdep.cpu.brand_string")}, '
        f'{int(sh("sysctl -n hw.memsize")) / 2**30:.0f} GiB RAM, {free:.0f} GB free disk, Python {sys.version.split()[0]}, '
        f'{sh("ollama --version")}')
# Peak need: the 64.5 GB vector file (Stage 5b, deleted after) plus models and outputs
assert free > 30, f'only {free:.0f} GB free'
mark_done(STAGE, info)
status(f'Stage 0 preflight: {info}')
