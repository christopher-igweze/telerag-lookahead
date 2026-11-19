# Smarter prediction for lookahead retrieval

A simulation study of TeleRAG's lookahead prefetching (arXiv 2502.20969): how close can smarter
predictors get to the best possible cluster hit rate at small GPU budgets? No GPU search is run;
everything is computed from TeleRAG's published IVF4096 centroids and cluster sizes, Contriever
query embeddings, and streamed Llama 3.2 3B generations.

## Run from scratch

Requirements: an Apple silicon Mac, Homebrew, Python 3.11, about 85 GB free disk at peak
(the 64.5 GB vector file used by Stage 5b is deleted right after), and a network connection.

```bash
cd "Final Project"
nohup ./run_all.sh > logs/run_all.log 2>&1 &
tail -f logs/run_all.log      # stage starts and ends
cat STATUS.md                 # what is done, what is running
```

`run_all.sh` creates the virtual environment from `requirements.txt`, installs Ollama if needed,
pulls `llama3.2:3b-instruct-q4_K_M`, then runs every stage in order under `caffeinate`. It also clones the TeleRAG repo into `ext/TeleRAG` (budgets and reference code) and fetches
TeleRAG's small published files (centroids, cluster sizes, pipeline logs) into `data/telerag/`.

**Interrupted?** Run `run_all.sh` again. Every stage writes small files atomically
(`.tmp` then rename), skips what already exists, and marks itself with `work/<stage>/_DONE`;
generation appends one fsync'd JSON line per output. Once everything is done, a rerun finishes in seconds.

## Stages (`src/`)

| Stage | Script | Output |
|---|---|---|
| 0 | `s0_preflight.py` | machine info in `STATUS.md` |
| 1 | `s1_questions.py` | `work/questions/` (TeleRAG's 1,024 questions per dataset, splits for seeds 0 to 2) |
| 2 | `s2_index.py` | `work/index/` (centroids, cluster sizes in rows and bytes) |
| 3 | `s3_repro.py` | `work/repro/` (TeleRAG Tables 1 and 3 from TeleRAG's own logs) |
| 4 | `s4_qin.py` | `work/probe/` (q-in embeddings) |
| 5 | `s5_gen.py {iter0,hyde,subq,iter1}` | `work/gen/*.jsonl` (streamed tokens per generation) |
| 5b | `s5b_retrieve.py` | `work/retrieval/` (exact top 3 for Iter-RetGen round 1) |
| 6 | `s6_encode.py` | `work/encoded/` (prefetch query, q-out, partial rewrites every 4 tokens) |
| 7 | `s7_simulate.py` | `work/sim/` (every predictor on every question, budget and nprobe) |
| 8 | `s8_checks.py` | `work/checks/` (four sanity checks, CPU scan rate, prediction cost) |
| 9 | `s9_results.py` | `results/summary.csv`, `results/figures/` |

Shared code: `common.py` (paths, crash-safe writers, encoder), `sim_core.py` (TeleRAG's prefetch rule,
with a self-test: `python src/sim_core.py`), `aggregate.py` (train-split hyperparameter selection).

`DECISIONS.md` lists every judgment call; `REPORT.md` is the write-up.
