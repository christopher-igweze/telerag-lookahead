# TeleRAG lookahead prediction study: plan

- [x] Stage 0 preflight: venv, Ollama + llama3.2:3b-instruct-q4_K_M, system info in STATUS.md
- [x] Stage 1 questions: TeleRAG's 1,024 per dataset, splits for seeds 0/1/2
- [x] Stage 2 index: TeleRAG centroids + cluster sizes (replaces handoff Stages 2 and 3)
- [x] Stage 3 reproduction: Table 1 overlap and Table 3 hit rates from TeleRAG logs (gate for generation)
- [x] Stage 4 encode q-in
- [x] Stage 5a generation: HyDE, SubQuestion, Iter-RetGen a0
- [x] Stage 5b exact top-3 retrieval for q + a0 over TeleRAG vectors, passage text
- [x] Stage 5c generation: Iter-RetGen a1
- [x] Stage 6 encode q-outs and partial checkpoints
- [x] Stage 7 simulator and predictors A1 to A7, Best
- [x] Stage 8 checks
- [x] Stage 9 summary.csv, four figures, REPORT.md, README.md

## Review (2026-11-20)
- All stages ran end to end through `run_all.sh`; a rerun takes 5 s.
- Bugs caught by checks and fixed: sub-question parsing for Llama formats (decision 34), 0-based faiss ids used as passage ids in Stage 5b (decision 35), Check 4 applied to budget-reallocating predictors (decision 36).
- Headline: Best closes 65 to 80% of the oracle gap at 1.25 GiB; A4 (size) and A3 (streaming, on long rewrites) carry it; A5, A6, A7 add little.

# Presentation (Fri 2026-12-04, 10 min talk + demo, .pptx upload)
- [x] Demo: `src/demo.py`, one question, replay of saved Llama rewrite by default, `--live` via Ollama, predictors vs oracle at 1.25 GiB
- [x] Demo self-check: replay numbers match `work/sim` for the same question
- [x] Deck: .pptx in `presentation/`, about 10 slides, speaker notes with timing, demo slide
- [ ] Backup screen recording of the demo for the deck
- [x] Proposal feedback in the deck: TeleRAG design figure (slide 2), related work (slide 3), our pipeline diagram (slide 5), core vs extras (slide 6); 13 slides, notes 490 s

# Paper (Fri 2026-12-11, IEEE double-column PDF + GitHub link)
- [x] IEEE LaTeX from REPORT.md: paper/main.pdf, 6 pages, Table I checked against summary.csv (90 cells)
- [ ] Proposal feedback in the paper: related work subsection on prefetching and caching (refs in refs.bib), pipeline diagram figure, core vs extras sentence
- [x] GitHub remote: github.com/christopher-igweze/telerag-lookahead, public

# Final submission (Fri 2026-12-11): lecturer feedback, add a TeleRAG comparison on speed and cost
- [x] Stage 10 `src/s10_compare.py`: results/telerag_comparison.csv and telerag_overhead.csv (nprobe 256)
- [x] Paper Section VI "Comparison with TeleRAG: Speed and Cost", Tables III and IV, no-GPU paragraph; email removed; 7 pages
- [x] REPORT.md comparison section and stronger no-GPU limitation
- [x] Slide 12 head to head with TeleRAG; limitations card names the missing GPU
- [x] `submission/` folder: paper PDF, slides, code zip from git archive, README.txt; pushed to origin/main

## Review (2026-12-11)
- Best beats TeleRAG on hit rate at every budget, but on estimated scan time it is within 3.6 ms and slightly slower in five of six cells at 1.25 and 2.5 GiB; at 7 GiB it cuts HyDE from 8.5 to 2.7 ms.
- Cost: about 41 extra encoder calls per HyDE question (0.48 s GPU time inside a 4.8 s window); same GPU memory.
- No GPU: no speedup can be claimed; the paper says so in Section VI and in Limitations.
