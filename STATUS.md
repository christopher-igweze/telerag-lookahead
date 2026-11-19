# Status

## Now (2026-11-19 14:00)
- Running: `run_all.sh` (nohup). Stage 5 generation, Iter-RetGen a0 on NQ, then HotpotQA, TriviaQA, then HyDE and SubQuestion (about 12 to 14 h total).
- Running in parallel: 64.5 GB vector download for the Stage 5b exact retrieval pass (curl, resumable, about 2 h).
- Done: Stages 0 to 4. Reproduction of TeleRAG Tables 1 and 3 from its logs passes except Iter-RetGen Table 3 (DECISIONS 30, 31).
- Simulator, checks and figures were tested end to end on TeleRAG's GPT-3.5 logs (128 NQ questions): A1 matches the repo rule exactly, checks 2 to 4 pass.
- Recovery after any interruption: `nohup ./run_all.sh > logs/run_all.log 2>&1 &`

## Log
- 2026-11-19 13:15 Stage 1 questions done: 3072 questions (1,024 per dataset), splits for seeds 0/1/2
- 2026-11-19 13:15 Stage 2 index done: 21,015,324 vectors, 64,559,075,328 bytes (60.13 GiB, 64.56 GB); cluster MB min/median/max 0.03/12.11/171.65
- 2026-11-19 13:20 Stage 0 preflight: macOS 26.5.2, Apple M4, 16 GiB RAM, 81 GB free disk, Python 3.11.14, ollama version is 0.40.16
- 2026-11-19 13:20 Stage 3 repro nq: hyde hit 0.873 @ 7 GB, overlap 0.731, subq hit 0.764 @ 7 GB, overlap 0.632, iter hit 0.506 @ 2.5 GB, overlap 0.892, selfrag hit 0.310 @ 1.25 GB, overlap 1.000
- 2026-11-19 13:23 Stage 3 repro hotpotqa: hyde hit 0.879 @ 7 GB, overlap 0.753, subq hit 0.755 @ 7 GB, overlap 0.625, iter hit 0.434 @ 2 GB, overlap 0.930, selfrag hit 0.677 @ 3 GB, overlap 1.000
- 2026-11-19 13:25 Stage 3 repro triviaqa: hyde hit 0.889 @ 7 GB, overlap 0.733, subq hit 0.771 @ 7 GB, overlap 0.617, iter hit 0.476 @ 2 GB, overlap 0.917, selfrag hit 0.711 @ 2.75 GB, overlap 1.000
- 2026-11-19 13:28 Stage 4 q-in encoded: 3 x 1,024 embeddings in work/probe/
- 2026-11-19 13:53 Stage 5 iter0 nq: 1024 lines in iter_nq.jsonl, 0.42 h
