# Smarter Prediction for Lookahead Retrieval

COSC 5606 Database Management Systems, final project, Group 13 (Algoma University, Brampton).
Victor Obichukwuka Anayo, Ifeanyi Igweze, Benjamin Ufedo Adegbe. Instructor: Md Al Maruf.

TeleRAG (Lin et al., MLSys 2026) speeds up retrieval-augmented generation by guessing which index
clusters a query will need and copying them to the GPU while the language model is still rewriting the
query. This project measures how good that guess is and how much better it can get. We simulate
TeleRAG's prefetching on its own 60 GiB IVF4096 index, 3,072 questions (NQ, HotpotQA, TriviaQA) and four
chatbot designs (HyDE, SubQuestion, Iter-RetGen, Self-RAG), and compare TeleRAG's rule with new
predictors: streaming re-guessing (A3), size-aware ranking (A4), and their combination (Best).

Main result, HyDE at 1.25 GiB of GPU memory: TeleRAG's guess finds 28.5% of the clusters the search
needs, Best finds 45.9%, and a perfect guess finds 53.2%. Best closes 65 to 80% of that gap across the
pipelines. No GPU search is run; search times are estimated from bytes missed.

## Repository layout

| Path | Contents |
|---|---|
| `run_all.sh` | Runs every stage in order; safe to rerun after an interruption |
| `src/` | One script per stage, plus shared code and the demo |
| `results/` | Outputs used in the paper: summary tables, figures, the TeleRAG comparison, a demo transcript |
| `requirements.txt` | Pinned Python packages |

## Requirements

An Apple silicon Mac (we used an M4 with 16 GiB), Homebrew, Python 3.11, a network connection and about
85 GB of free disk at the peak (the 64.5 GB vector file used by Stage 5b is deleted right after).
A full run took 10 h 41 min, most of it Llama 3.2 3B generating 12,288 rewrites.

## Run

```bash
git clone https://github.com/christopher-igweze/telerag-lookahead
cd telerag-lookahead
nohup ./run_all.sh > run_all.log 2>&1 &
tail -f run_all.log      # stage starts and ends
cat STATUS.md            # progress log written by the stages
```

`run_all.sh` creates `.venv` from `requirements.txt`, installs Ollama if needed, pulls
`llama3.2:3b-instruct-q4_K_M`, clones TeleRAG into `ext/TeleRAG`, downloads TeleRAG's published index
files and logs into `data/`, then runs every stage. Intermediate files go to `work/`, final ones to
`results/`. Every stage writes atomically and skips finished work, so if the run stops, start it again.

## Stages

| Stage | Script | Output |
|---|---|---|
| 0 | `s0_preflight.py` | machine details, disk check |
| 1 | `s1_questions.py` | TeleRAG's 1,024 questions per dataset, train/test splits for seeds 0 to 2 |
| 2 | `s2_index.py` | centroids and cluster sizes in rows and bytes |
| 3 | `s3_repro.py` | TeleRAG's Tables 1 and 3 recomputed from its own logs |
| 4 | `s4_qin.py` | question embeddings (Contriever) |
| 5 | `s5_gen.py {iter0,hyde,subq,iter1}` | streamed Llama rewrites, one JSON line each |
| 5b | `s5b_retrieve.py` | exact top-3 retrieval for Iter-RetGen round 1 |
| 6 | `s6_encode.py` | embeddings of the final query and of the partial rewrite every 4 tokens |
| 7 | `s7_simulate.py` | every predictor on every question, budget and nprobe |
| 8 | `s8_checks.py` | sanity checks, CPU scan rate, cost of a prediction |
| 9 | `s9_results.py` | `results/summary.csv`, `per_seed.csv`, `chosen_configs.csv`, `figures/` |
| 10 | `s10_compare.py` | `results/telerag_comparison.csv`, `results/telerag_overhead.csv` |

Shared code: `common.py` (paths, crash-safe writers, encoder), `sim_core.py` (TeleRAG's prefetch rule;
`python src/sim_core.py` runs its self-test), `aggregate.py` (hyperparameters picked on the train half).

## Demo

The demo replays one saved rewrite token by token while TeleRAG and Best prefetch clusters, then prints
each method's hit rate for that question next to the study-wide number. It reads the files a full run
creates in `work/`, so it needs the run first:

1. Run `./run_all.sh` as in [Run](#run) and wait for `all stages done` (about 11 hours). This installs
   the Python packages, Ollama and the Llama model, downloads TeleRAG's files and builds `work/`.
2. Then start the demo:

```bash
.venv/bin/python src/demo.py                 # HyDE question, 1.25 GiB
.venv/bin/python src/demo.py --random        # a random test question
.venv/bin/python src/demo.py --live          # fresh rewrite from Ollama (needs `ollama serve`)
.venv/bin/python src/demo.py --selfcheck     # replay hit rates must equal the simulation's
```

Started before a full run, the demo stops with a message saying so.

Without running anything, `results/demo/demo_replay.txt` shows the output of the default demo, and
`results/` holds every table and figure in the paper.
