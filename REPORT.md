# Smarter Prediction for Lookahead Retrieval

Draft course report. Every number below comes from `results/summary.csv`, `work/repro/`,
`work/checks/` or `STATUS.md`; every judgment call is listed in `DECISIONS.md`.

## Summary

(Filled in after Stage 9.)

## Setup

**What TeleRAG does.** While the LLM rewrites the question (q-in) into a retrieval query (q-out),
TeleRAG copies IVF clusters to the GPU, ranking them by q-in and filling a byte budget nearest-first
(skipping clusters that do not fit). A cluster "hits" if it is among q-out's top 256 clusters
(nprobe 256) and was copied in time.

**What was actually run.**

- *Index.* TeleRAG's own IVF4096 FlatIP index over wiki_dpr (21,015,324 passages), with the exact
  centroids and cluster sizes published in the HF dataset `lauyeeyu/TeleRAG-Dataset`. Cluster bytes are
  rows x 768 x 4; the total is 64,559,075,328 bytes (60.1 GiB; the paper says 61 GB). Cluster sizes range
  from 0.03 to 171.7 MiB (median 12.1 MiB).
- *Encoder.* `facebook/contriever-msmarco`, mean of the last hidden state, raw inner product, as in
  TeleRAG's `calculate_hit_rate.py`.
- *Questions.* The exact 1,024 questions per dataset in TeleRAG's logs (NQ test, HotpotQA dev,
  TriviaQA test). Each question has a fixed 50/50 train/test label for split seeds 0, 1 and 2,
  stratified by dataset.
- *Generations.* Llama 3.2 3B Instruct (Ollama, `q4_K_M`), temperature 0, seed 0, up to 256 new
  tokens, streamed and logged token by token. TeleRAG's FlashRAG prompts were reused verbatim from
  its logs. Pipelines: HyDE (q-out = the generated passage), SubQuestion (q-out = each parsed
  sub-question; hit rate is the mean over sub-questions, as the repo computes it), Iter-RetGen
  (retrieval rounds 1 and 2 are scored, q-out = q-in + previous answer; the prefetch set persists
  across rounds and each round may add up to the budget), and Self-RAG as a control (q-out = q-in).
- *Iter-RetGen retrieval.* Round-0 documents come from TeleRAG's logs (they depend only on the
  question). Round-1 documents come from an exact top-3 search (nprobe 256) over TeleRAG's raw
  vectors, in one pass over the 64.5 GB file.
- *Simulation.* Budgets of 1.25, 2.5, 3, 7 and 10 GiB, with a cumulative 10 GiB cap per question
  as in the repo. nprobe 256 is the main setting; 128 and 512 are robustness checks. Each predictor
  walks its top 1,024 clusters, as A1 does.

**Deviations from the proposal and handoff** (details in `DECISIONS.md`):

1. Contriever and TeleRAG's published index instead of DPR embeddings and a self-trained
   IVF4096,PQ64 index. This follows TeleRAG's repo and makes its tables reproducible; handoff Stages 2
   and 3 became downloads (decision 2).
2. TeleRAG's own question sample instead of a fresh seed-0 sample (decision 5).
3. SubQuestion hit rate is the mean over sub-questions (repo) instead of the union target (decision 9).
4. A3 is causal: what is chosen at checkpoint d_j is what gets copied during the next interval, so
   the finished q-out never chooses bytes. With no tokens, A3 equals A1 (decision 21).
5. A6 regresses the drift (q-out minus q-in) rather than q-out itself, so that ridge shrinkage
   falls back to A1 (decision 25).
6. Embeddings are stored instead of top-512 probe lists (decision 17), and simulation output is one
   parquet per pipeline, dataset and seed (decision 27).

## Results

(Filled in after Stage 9: RQ1 oracle headroom, RQ2 streaming re-prediction, RQ3 size-aware,
popularity and drift predictors, RQ4 per-question budgets and the combination.)

## Checks

**Reproduction from TeleRAG's own logs (Stage 3).** This uses the repo's conventions and its GPT-3.5 and
Self-RAG logs, which are what the paper's Table 3 was computed from.

| Check | Ours | Paper (arXiv v4) |
|---|---|---|
| Table 3, NQ, RTX 4090 budgets: HyDE @ 7 GB | 87.3% | 87.3% |
| SubQuestion @ 7 GB | 76.4% | 76.4% |
| Self-RAG @ 1.25 GB | 31.0% | 31.0% |
| Iter-RetGen @ 2.5 GB | 50.6% | 45.1% |
| Table 1 overlap, HyDE (NQ / HotpotQA / TriviaQA) | 73.1 / 75.3 / 73.3 | 73.1 / 75.3 / 73.1 |
| Table 1 overlap, SubQuestion | 63.2 / 62.5 / 61.7 | 63.2 / 62.5 / 61.6 |
| Table 1 overlap, Iter-RetGen round 1 | 83.8 / 89.4 / 86.3 | 83.8 / 89.4 / 86.1 |

Only Iter-RetGen's Table 3 entry is off. The same log reproduces its Table 1 row, so the data is
the paper's. The paper gives no formula for multi-round hit rate. The repo's rule (mean over rounds
0, 1, 2, with round 0 scoring 0 because nothing was prefetched) gives 50.6%. None of the variants we
tried gives 45.1%: clearing the cache between rounds gives 38.8%, always prefetching from the
question gives 48.5%, and the topk 5 and 10 logs give 50.7% and 50.8% (decisions 30 and 31). Round 2
reproduces at 94.7% because GPT-3.5's first and second answers are identical for 59% of NQ
questions; Llama's are not, so our Iter-RetGen condition is new in any case.

(Checks 1 to 4 on the Llama generations are filled in after Stage 8.)

## Limitations

(Filled in after Stage 9.)

## How to reproduce

See `README.md`: `nohup ./run_all.sh > logs/run_all.log 2>&1 &`, then rerun the same command after any
interruption.
