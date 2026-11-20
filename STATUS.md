# Status

## Now (2026-11-19 17:40)
- Running: `run_all.sh` (nohup). Stage 5 HyDE generation, NQ and HotpotQA done, TriviaQA running (about 1.5 h), then SubQuestion (about 4 to 5 h), Stage 5b, Iter-RetGen round 1, Stages 6 to 9.
- Done: Stages 0 to 4, Iter-RetGen a0 for all 3 datasets (3,072 generations).
- Vector download done (17:03): 64,559,076,734 bytes, SHA-256 matches Hugging Face (d2ac9dd3...04669b) despite the network drops.
- DPR passage text prefetched (17:39): 4,694,541,059 bytes, gzip CRC OK. No stage needs the network from here on.
- Disk: 13 GiB free; the vector file is deleted after Stage 5b.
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
