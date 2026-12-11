#!/bin/bash
# Single entry point. Every stage skips finished work, so after any interruption just run it again:
#   nohup ./run_all.sh > logs/run_all.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data work results/figures logs
[ -x .venv/bin/python ] || { python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; }
PY="$(pwd)/.venv/bin/python"
MODEL=llama3.2:3b-instruct-q4_K_M

command -v ollama >/dev/null || brew install ollama
pgrep -x ollama >/dev/null || { nohup ollama serve > logs/ollama_serve.log 2>&1 & sleep 5; }
ollama list | grep -q "$MODEL" || ollama pull "$MODEL"

run() {  # run <log name> <script> [args]: each stage under caffeinate, appending to its own log
  local name=$1; shift
  echo "$(date '+%F %T') start $name"
  (cd src && caffeinate -dimsu "$PY" "$@") >> "logs/$name.log" 2>&1
  echo "$(date '+%F %T') end   $name"
}

run s0_preflight s0_preflight.py
[ -d ext/TeleRAG ] || git clone -q --depth 1 https://github.com/uw-syfi/TeleRAG ext/TeleRAG
run dl_small     dl_small.py
run s1_questions s1_questions.py
run s2_index     s2_index.py
run s3_repro     s3_repro.py
run s4_qin       s4_qin.py
run s5_iter0     s5_gen.py iter0
run s5_hyde      s5_gen.py hyde
run s5_subq      s5_gen.py subq
run s5b_retrieve s5b_retrieve.py
run s5_iter1     s5_gen.py iter1
run s6_encode    s6_encode.py
run s7_simulate  s7_simulate.py
run s8_checks    s8_checks.py
run s9_results   s9_results.py
run s10_compare s10_compare.py
echo "$(date '+%F %T') all stages done"
