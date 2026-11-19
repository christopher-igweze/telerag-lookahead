# TeleRAG lookahead prediction study: plan

- [ ] Stage 0 preflight: venv, Ollama + llama3.2:3b-instruct-q4_K_M, system info in STATUS.md
- [ ] Stage 1 questions: TeleRAG's 1,024 per dataset, splits for seeds 0/1/2
- [ ] Stage 2 index: TeleRAG centroids + cluster sizes (replaces handoff Stages 2 and 3)
- [ ] Stage 3 reproduction: Table 1 overlap and Table 3 hit rates from TeleRAG logs (gate for generation)
- [ ] Stage 4 encode q-in
- [ ] Stage 5a generation: HyDE, SubQuestion, Iter-RetGen a0
- [ ] Stage 5b exact top-3 retrieval for q + a0 over TeleRAG vectors, passage text
- [ ] Stage 5c generation: Iter-RetGen a1
- [ ] Stage 6 encode q-outs and partial checkpoints
- [ ] Stage 7 simulator and predictors A1 to A7, Best
- [ ] Stage 8 checks
- [ ] Stage 9 summary.csv, four figures, REPORT.md, README.md
