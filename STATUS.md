ALL STAGES DONE (2026-11-19 23:56). Total run time 10 h 41 min of wall clock, from Stage 1 at 13:15 to Stage 9 at 23:56, including the 64.5 GB download, about 9 h of Llama generation and one Stage 5b rerun (decision 35). A rerun of `run_all.sh` now finishes in 5 seconds.

# Status

## Now (2026-11-20 00:00)
- Results: `results/summary.csv`, `results/figures/` (4 figures), write-up in `REPORT.md`.
- Checks: overlap close to the paper's Table 1, A1 monotone 12/12, Self-RAG gain 0.0, 0 oracle violations by fixed-budget predictors (decision 36).
- 12,288 Llama generations, none skipped.

## Log
- 2026-11-19 13:15 Stage 1 questions done: 3072 questions (1,024 per dataset), splits for seeds 0/1/2
- 2026-11-19 13:15 Stage 2 index done: 21,015,324 vectors, 64,559,075,328 bytes (60.13 GiB, 64.56 GB); cluster MB min/median/max 0.03/12.11/171.65
- 2026-11-19 13:20 Stage 0 preflight: macOS 26.5.2, Apple M4, 16 GiB RAM, 81 GB free disk, Python 3.11.14, ollama version is 0.40.16
- 2026-11-19 13:20 Stage 3 repro nq: hyde hit 0.873 @ 7 GB, overlap 0.731, subq hit 0.764 @ 7 GB, overlap 0.632, iter hit 0.506 @ 2.5 GB, overlap 0.892, selfrag hit 0.310 @ 1.25 GB, overlap 1.000
- 2026-11-19 13:23 Stage 3 repro hotpotqa: hyde hit 0.879 @ 7 GB, overlap 0.753, subq hit 0.755 @ 7 GB, overlap 0.625, iter hit 0.434 @ 2 GB, overlap 0.930, selfrag hit 0.677 @ 3 GB, overlap 1.000
- 2026-11-19 13:25 Stage 3 repro triviaqa: hyde hit 0.889 @ 7 GB, overlap 0.733, subq hit 0.771 @ 7 GB, overlap 0.617, iter hit 0.476 @ 2 GB, overlap 0.917, selfrag hit 0.711 @ 2.75 GB, overlap 1.000
- 2026-11-19 13:28 Stage 4 q-in encoded: 3 x 1,024 embeddings in work/probe/
- 2026-11-19 13:53 Stage 5 iter0 nq: 1024 lines in iter_nq.jsonl, 0.42 h
- 2026-11-19 14:17 Stage 5 iter0 hotpotqa: 1024 lines in iter_hotpotqa.jsonl, 0.26 h
- 2026-11-19 14:39 Stage 5 iter0 triviaqa: 1024 lines in iter_triviaqa.jsonl, 0.37 h
- 2026-11-19 16:11 Stage 5 hyde nq: 1024 lines in hyde_nq.jsonl, 1.53 h
- 2026-11-19 17:38 Stage 5 hyde hotpotqa: 1024 lines in hyde_hotpotqa.jsonl, 1.45 h
- 2026-11-19 18:46 Stage 5 hyde triviaqa: 1024 lines in hyde_triviaqa.jsonl, 1.13 h
- 2026-11-19 19:46 Stage 5 subq nq: 1024 lines in subq_nq.jsonl, 1.00 h
- 2026-11-19 20:37 Stage 5 subq hotpotqa: 1024 lines in subq_hotpotqa.jsonl, 0.85 h
- 2026-11-19 21:29 Stage 5 subq triviaqa: 1024 lines in subq_triviaqa.jsonl, 0.87 h
- 2026-11-19 21:34 Stage 5b exact pass done; deleted list_codes_tab.pt
- 2026-11-19 21:36 Stage 5b retrieval done: 3072 queries; id offset to psgs = 0 (text match 1.000); 1258 queries identical to TeleRAG round 1, top-3 ids agree on 0.001 of them
- 2026-11-19 21:40 Stage 5b rerun needed: the line above used 0-based faiss ids as passage ids (off by one). Fixed (DECISIONS 35); bad outputs moved to work/_quarantine/, 20 round-1 generations discarded.
- 2026-11-19 21:56 Stage 5b retrieval done: 3072 queries; doc id = faiss id + 1 (median score gap 0.0001); 1258 queries identical to TeleRAG round 1, top-3 set overlap with their logged docs 0.681; psgs id offset 0 (text match 1.000)
- 2026-11-19 22:18 Stage 5 iter1 nq: 2048 lines in iter_nq.jsonl, 0.36 h
- 2026-11-19 22:40 Stage 5 iter1 hotpotqa: 2048 lines in iter_hotpotqa.jsonl, 0.37 h
- 2026-11-19 23:01 Stage 5 iter1 triviaqa: 2048 lines in iter_triviaqa.jsonl, 0.36 h
- 2026-11-19 23:39 Stage 6 encoding done (work/encoded/)
- 2026-11-19 23:41 Stage 7 sim selfrag triviaqa: 1024 questions, 1024 windows
- 2026-11-19 23:41 Stage 7 sim selfrag nq: 1024 questions, 1024 windows
- 2026-11-19 23:41 Stage 7 sim selfrag hotpotqa: 1024 questions, 1024 windows
- 2026-11-19 23:45 Stage 7 sim iter nq: 1024 questions, 2048 windows
- 2026-11-19 23:47 Stage 7 sim iter triviaqa: 1024 questions, 2048 windows
- 2026-11-19 23:47 Stage 7 sim iter hotpotqa: 1024 questions, 2048 windows
- 2026-11-19 23:47 Stage 7 sim subq nq: 1024 questions, 1024 windows
- 2026-11-19 23:50 Stage 7 sim subq hotpotqa: 1024 questions, 1024 windows
- 2026-11-19 23:51 Stage 7 sim hyde hotpotqa: 1024 questions, 1024 windows
- 2026-11-19 23:51 Stage 7 sim hyde nq: 1024 questions, 1024 windows
- 2026-11-19 23:52 Stage 7 sim subq triviaqa: 1024 questions, 1024 windows
- 2026-11-19 23:53 Stage 7 sim hyde triviaqa: 1024 questions, 1024 windows
- 2026-11-19 23:56 Check 1 overlap (ours, Llama) hyde/nq 70.5, hyde/hotpotqa 72.5, hyde/triviaqa 71.5, subq/nq 67.3, subq/hotpotqa 63.5, subq/triviaqa 64.1, iter/nq 83.9, iter/hotpotqa 90.9, iter/triviaqa 87.5, selfrag/nq 100.0, selfrag/hotpotqa 100.0, selfrag/triviaqa 100.0; Table 1 (GPT-3.5): {'hyde': (73.1, 75.3, 73.1), 'subq': (63.2, 62.5, 61.6), 'iter': (83.8, 89.4, 86.1), 'selfrag': (100, 100, 100)}
- 2026-11-19 23:56 Check 2 A1 monotone in budget: 12/12 cells
- 2026-11-19 23:56 Check 3 Self-RAG max |gain| vs A1 (points): {'A3': 0.0, 'A6': 0.0}
- 2026-11-19 23:56 Check 4 oracle violations by fixed-budget predictors: 0; budget-reallocating A7 / Best-with-A7 above an oracle in 8 cells (by at most 0.22 points)
- 2026-11-19 23:56 Measured CPU scan rate 71.5 GB/s, re-rank 0.108 ms, partial encode 11.8 ms on mps
- 2026-11-19 23:57 Stage 9 results: results/summary.csv (16560 rows), 4 figures in results/figures/
- 2026-12-11 12:41 Stage 10 comparison: 36 rows in results/telerag_comparison.csv, overhead in results/telerag_overhead.csv
- 2026-12-11 12:55 Stage 10 comparison: 36 rows in results/telerag_comparison.csv, overhead in results/telerag_overhead.csv
