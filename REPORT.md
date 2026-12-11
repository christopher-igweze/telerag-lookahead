# Smarter Prediction for Lookahead Retrieval

Course report. Every number below comes from `results/summary.csv`, `work/repro/`,
`work/checks/` or `STATUS.md`; every judgment call is listed in `DECISIONS.md`.

## Summary

All numbers are test-split means over three train/test splits, at nprobe 256, averaged over NQ,
HotpotQA and TriviaQA, unless stated otherwise.

- **There is a lot of headroom at small budgets.** At 1.25 GiB the count oracle reaches 53.2% hit rate on
  HyDE against TeleRAG's 28.5%, with similar gaps on the other pipelines (18 to 25 points).
- **Size awareness is the biggest single gain at small budgets.** Ranking clusters by learned hit chance
  per byte (A4) closes 47 to 77% of the gap at 1.25 GiB on the three generation pipelines (100% on Self-RAG). It does this by reaching more, smaller clusters,
  so it raises the cluster hit rate but not the share of bytes covered.
- **Streaming re-prediction helps where the rewrite is long.** Re-ranking every 4 tokens from the partial
  rewrite (A3) adds 7 to 13 points on HyDE and 4 to 5 on SubQuestion, but under 1 point on Iter-RetGen,
  whose answers are 3 to 4 tokens long. It closes 87 to 93% of the HyDE gap at 7 and 10 GiB.
- **Popularity (A5), learned drift (A6) and per-question budgets (A7) add little or nothing.**
- **The combination (Best) closes 65 to 80% of the gap at 1.25 GiB** on the three generation pipelines (100% on Self-RAG) (HyDE 45.9% vs 28.5% for TeleRAG),
  consistently on every dataset, with 95% intervals of at most plus or minus 2.5 points.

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

**Deviations from the proposal and our study plan** (details in `DECISIONS.md`):

1. Contriever and TeleRAG's published index instead of DPR embeddings and a self-trained
   IVF4096,PQ64 index. This follows TeleRAG's repo and makes its tables reproducible; study plan stages 2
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

Hit rate (%) at nprobe 256, mean of 3 datasets x 3 splits (full table: `results/summary.csv`; figures in
`results/figures/`). Hyperparameters (A3's mixing weight, A5's lambda, Best's options) are chosen on the
train half of each split at nprobe 256, separately per budget.

| Pipeline | Predictor | 1.25 GiB | 2.5 GiB | 3 GiB | 7 GiB | 10 GiB |
|---|---|---|---|---|---|---|
| HyDE | A1 (TeleRAG) | 28.5 | 50.7 | 57.8 | 86.0 | 92.2 |
| | A3 streaming | 37.8 | 62.5 | 71.2 | 98.1 | 99.4 |
| | A4 size-aware | 40.0 | 59.7 | 65.3 | 88.1 | 93.5 |
| | Best | 45.9 | 71.0 | 77.9 | 98.2 | 99.5 |
| | A2a count oracle | 53.2 | 80.8 | 88.1 | 100.0 | 100.0 |
| SubQuestion | A1 | 25.7 | 45.4 | 51.9 | 79.3 | 86.3 |
| | Best | 37.2 | 56.2 | 61.7 | 84.6 | 90.8 |
| | A2a | 43.3 | 65.2 | 71.5 | 96.1 | 99.4 |
| Iter-RetGen | A1 | 45.2 | 76.7 | 82.8 | 98.1 | 98.4 |
| | Best | 61.9 | 85.0 | 89.2 | 98.9 | 99.2 |
| | A2a | 65.9 | 89.7 | 93.7 | 100.0 | 100.0 |
| Self-RAG | A1 | 30.9 | 60.8 | 72.3 | 100.0 | 100.0 |
| | Best | 52.8 | 80.1 | 87.4 | 100.0 | 100.0 |
| | A2a | 52.8 | 80.1 | 87.4 | 100.0 | 100.0 |

**RQ1: How much headroom is there?** At 1.25 GiB the count oracle (A2a) beats TeleRAG by 24.7 points on
HyDE, 17.6 on SubQuestion, 20.7 on Iter-RetGen and 21.9 on Self-RAG. At 7 GiB the gap stays large for HyDE
(14.0) and SubQuestion (16.8) and nearly vanishes for Iter-RetGen (1.9) and Self-RAG (0), whose queries
barely move. In bytes the picture differs: at 1.25 GiB the byte oracle (A2b) covers only 2 to 4 points
more of q-out's bytes than TeleRAG (HyDE 30.9% vs 28.5%), because the budget, not the choice, is the
limit. Byte headroom opens up at 7 GiB (HyDE 100% vs 86.7%, SubQuestion 94.0% vs 80.4%).

**RQ2: Does streaming re-prediction help?** A3 re-ranks clusters from the partial rewrite every k
tokens; whatever is chosen at a checkpoint is copied during the next interval, so it never uses text it
has not seen yet. On HyDE it adds 7.2 to 13.4 points (gap closed 38 to 44% at 1.25 to 3 GiB, 87 to 93%
at 7 to 10 GiB). On SubQuestion it adds 4.3 to 5.2 points (24 to 34%). On Iter-RetGen it adds only 0.4 to
1.0 points, because Llama's answers are 3 to 4 tokens long, so there is almost no stream to read. On
Self-RAG it adds exactly 0, as it must. Shorter intervals are better (Figure 3): on HyDE at 1.25 GiB,
k = 4 adds 9.3 points, k = 8 adds 5.1 and k = 16 adds 3.4. Re-ranking costs 0.11 ms and encoding a
partial rewrite 11.8 ms on the M4's GPU, well under the roughly 100 ms Llama 3.2 3B took to write 4 tokens
here (25 ms per token), so k = 4 is affordable. The encoding cost was measured with the GPU otherwise idle;
running it on the same GPU as the LLM slowed generation sharply during development, so a deployment
should encode on a separate device or the CPU (19.7 ms there).

**RQ3: Do size, popularity or learned drift help?**

- *Size (A4).* A4 ranks clusters by their learned chance of being hit (per rank bucket, from the train
  half) divided by their size. It closes 47% of the gap on HyDE, 60% on SubQuestion and 77% on Iter-RetGen
  at 1.25 GiB, falling to 13 to 16% at 7 and 10 GiB. On Self-RAG it matches the oracle exactly: q-out
  equals q-in, so every top-256 cluster is a sure hit and filling the smallest first is optimal.
  The catch is that it wins by reaching more small clusters. The share of q-out's bytes that is cached,
  and so the work left for a CPU fallback, does not improve: Best's byte coverage at 1.25 GiB is 26.7% on
  HyDE against 28.5% for TeleRAG, and the estimated fallback scan time is unchanged (47 vs 46 ms at the
  measured 71.5 GB/s).
- *Popularity (A5).* Adding how often a cluster was a target in training changes hit rate by at most 0.1
  points; the train half picks lambda = 0 or a small value (0.05 or 0.1).
- *Drift (A6).* Predicting q-out as q-in plus a learned drift closes 2 to 16% of the gap on HyDE, 2 to 7%
  on SubQuestion, and nothing on Iter-RetGen.

**RQ4: Do per-question budgets help, and how far does the combination go?**

- *Per-question budgets (A7).* Giving each question a budget proportional to its predicted rewrite
  length (mean B over the questions) changes hit rate by -3 to +4% of the gap, which is noise. Using the
  true length (A7, oracle length) is clearly worse: most questions get less than B and the long ones gain
  little from more.
- *The combination (Best).* Best uses A3's schedule on the drift prediction with A4's size-aware
  ranking, with A7 on or off as the train half prefers. At 1.25 GiB it closes 71% of the gap on HyDE, 65%
  on SubQuestion, 80% on Iter-RetGen and 100% on Self-RAG. Its gain over TeleRAG holds on every dataset
  (HyDE 17 to 18 points, SubQuestion 10 to 13, Iter-RetGen 15 to 19 at 1.25 GiB), and the 95% intervals
  over the three splits are at most plus or minus 2.5 points. At 7 and 10 GiB, Best brings HyDE to 98 to 99.5%
  and cuts its estimated fallback scan from 8.5 ms to 2.7 ms at 7 GiB.

**Robustness to nprobe.** With the same choices (made at nprobe 256), Best still beats TeleRAG at
nprobe 512 on every pipeline and budget (HyDE 27.7% vs 15.1% at 1.25 GiB). At nprobe 128 it beats TeleRAG
on HyDE and SubQuestion but not on Iter-RetGen (69.0% vs 76.1% at 1.25 GiB), because A4's hit chances per
rank bucket were learned against nprobe 256 targets. At nprobe 128, plain A3 without A4 beats Best on
HyDE (65.4% vs 58.4%) and SubQuestion (50.3% vs 48.9%). A deployment should learn A4's table for the nprobe
it serves.

## Comparison with TeleRAG: speed, memory and overhead

Stage 10 (`src/s10_compare.py`) puts TeleRAG's rule (A1) and Best side by side at equal GPU memory, at
nprobe 256, test-half means over 3 datasets x 3 splits (`results/telerag_comparison.csv`,
`results/telerag_overhead.csv`). Scan time is an estimate: missed bytes divided by the 71.5 GB/s CPU scan
rate measured on the Apple M4. No GPU search was timed.

| Pipeline | GiB | Hit % TeleRAG | Hit % Best | Bytes % TeleRAG | Bytes % Best | Scan ms TeleRAG | Scan ms Best |
|---|---|---|---|---|---|---|---|
| HyDE | 1.25 | 28.5 | 45.9 | 28.5 | 26.7 | 46.1 | 47.3 |
| | 2.5 | 50.7 | 71.0 | 51.2 | 52.7 | 31.8 | 31.5 |
| | 7 | 86.0 | 98.2 | 86.7 | 96.3 | 8.5 | 2.7 |
| SubQuestion | 1.25 | 25.7 | 37.2 | 25.9 | 22.1 | 103.1 | 104.0 |
| | 2.5 | 45.4 | 56.2 | 46.2 | 41.9 | 85.5 | 87.0 |
| | 7 | 79.3 | 84.6 | 80.4 | 81.0 | 41.6 | 41.5 |
| Iter-RetGen | 1.25 | 45.2 | 61.9 | 44.7 | 41.9 | 73.5 | 77.1 |
| | 2.5 | 76.7 | 85.0 | 76.8 | 74.6 | 31.8 | 35.0 |
| | 7 | 98.1 | 98.9 | 98.2 | 98.5 | 2.4 | 2.0 |

Overhead per question. The window is the time the LLM is busy (prefill and decode) before q-out is ready,
summed over rounds; it is the time a prefetch can hide in. A call is one ranking and, after the first, one
encoding of the partial rewrite. Encoding takes 11.8 ms on the M4's GPU and 19.7 ms on its CPU (measured
in Stage 10), and a re-ranking 0.11 ms.

| Pipeline | Window (s) | Calls TeleRAG | Calls Best | Extra re-rank (ms) | Extra encode GPU (ms) | Extra encode CPU (ms) | Share of window GPU / CPU (%) |
|---|---|---|---|---|---|---|---|
| HyDE | 4.82 | 1 | 42.1 | 4.5 | 483 | 812 | 10.1 / 16.9 |
| SubQuestion | 3.19 | 1 | 30.9 | 3.2 | 351 | 590 | 11.1 / 18.6 |
| Iter-RetGen | 2.67 | 2 | 3.7 | 0.2 | 20 | 33 | 0.7 / 1.3 |
| Self-RAG | n/a | 1 | 1 | 0 | 0 | 0 | 0 / 0 |

- *Memory.* Both use the same budget. Best's own state is a 768 x 768 drift matrix (2.25 MiB) and a
  128-entry A4 table, under 0.2% of the smallest budget. Best needs less memory for a given hit rate: 71.0%
  on HyDE at 2.5 GiB beats TeleRAG at 3 GiB (57.8%), and 98.2% at 7 GiB beats TeleRAG at 10 GiB (92.2%).
- *Speed.* At 1.25 and 2.5 GiB Best's estimated scan is within 3.6 ms of TeleRAG's and slightly slower
  in five of six cells, because it caches more small clusters and leaves more bytes behind. Even the
  count oracle only gets HyDE at 1.25 GiB from 46.1 to 44.8 ms. At 7 GiB Best cuts HyDE's scan from 8.5 to
  2.7 ms (68% less) and Iter-RetGen's from 2.4 to 2.0 ms; SubQuestion is unchanged.
- *Overhead.* TeleRAG ranks once per round from the question. Best adds:
  - compute: about 41 extra encodings per HyDE question and 30 per SubQuestion question, 10 to 11% of
    the generation window on the GPU and 17 to 19% on the CPU; under 1.5% on Iter-RetGen, zero on Self-RAG.
    The re-rankings cost under 5 ms per question;
  - contention: the work runs inside the window, so it adds no latency unless it slows the LLM. Sharing
    the GPU with the LLM slowed generation sharply on the M4, so the encodings belong on the CPU or a
    second device;
  - integration: Best needs the LLM's tokens as they stream, TeleRAG only the question;
  - training: A4's table and A6's drift matrix are fitted once, offline, on logged rewrites, and A4's
    table must match the nprobe being served. TeleRAG needs no training.

In short, Best trades about a tenth of the generation window in encoder work for higher hit rates at
every budget and shorter estimated scans at 7 GiB and above. The scan times are estimates (see
Limitations).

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

**Checks on the Llama generations (Stage 8, `work/checks/checks.json`).**

1. *Overlap of the prefetch query's and q-out's top-256 clusters* (Table 1's measure), ours vs the paper
   (NQ / HotpotQA / TriviaQA): HyDE 70.5 / 72.5 / 71.5 vs 73.1 / 75.3 / 73.1; SubQuestion 67.3 / 63.5 /
   64.1 vs 63.2 / 62.5 / 61.6; Iter-RetGen round 1 83.9 / 90.9 / 87.5 vs 83.8 / 89.4 / 86.1; Self-RAG
   100 vs 100. Llama's rewrites drift about as far from the question as GPT-3.5's did.
2. *TeleRAG's hit rate never rises as the budget falls*: true in 12 of 12 pipeline and dataset cells.
3. *Self-RAG control*: A3 and A6 change hit rate by exactly 0.0 points, since q-out equals q-in.
4. *The oracles bound every predictor with a fixed per-question budget*: 0 cells where one beats an
   oracle by more than 0.1 point, over all budgets, nprobe values and splits. A7, and Best when it turns
   A7 on, move budget between questions (mean B), so a per-question oracle is not their bound; they
   pass the byte oracle in 8 Iter-RetGen cells at nprobe 512, by at most 0.22 points (decision 36).

**Other checks during the run.** The 64.5 GB vector file matched Hugging Face's SHA-256 despite network
drops. Round-1 retrieval for Iter-RetGen is verified by re-encoding every retrieved passage: its score
matches the stored search score to a median of 0.0001 (decision 35). The sub-question parser reproduces
TeleRAG's own parses of its GPT-3.5 outputs in 2,719 of 3,072 cases and handles every Llama format found
in a full audit (decision 34).

## Limitations

- **Simulation, not a GPU run.** We had no CUDA GPU, so no transfer, search or end-to-end response was
  timed. Hit rates come from which clusters are cached when q-out is ready, and scan times are estimates
  from missed bytes and the CPU scan rate (71.5 GB/s on the M4). This limits the comparison with TeleRAG in
  four ways. We cannot report a speedup, and our estimates are not on the same axis as TeleRAG's measured
  GPU latencies. The estimate is byte-bound and ignores per-cluster costs (kernel launches, transfer setup),
  where Best's cluster-count gains would pay off, so it is biased against Best at small budgets. The M4 has
  unified memory, so the copy TeleRAG hides does not exist on it, and its scan rate is not a server CPU's.
  Our generation windows come from a 4-bit Llama 3.2 3B on the M4 (26 to 29 ms per token); a GPU-served
  model decodes faster, so whether a 7 GiB copy (at least 0.23 s at PCIe 4.0 x16's 32 GB/s peak) fits the
  window, and how Best's encodings compete with the LLM on one GPU, would have to be measured.
- **Hit rate counts clusters, not bytes.** The size-aware gains (A4 and Best at small budgets) come from
  caching more small clusters; they do not reduce the bytes left to search elsewhere. Which metric
  matters depends on whether search time is driven by cluster count or by bytes scanned.
- **A different LLM.** Llama 3.2 3B (4-bit) stands in for GPT-3.5. Its rewrites differ: HyDE passages hit
  the 256-token cap on 46% of NQ questions, SubQuestion produces a median of 4 to 6 sub-questions (GPT-3.5:
  1 to 5) and about 0.5% Python code instead of questions, and Iter-RetGen answers are 3 to 4 tokens long.
  Streaming gains in particular depend on how long the rewrite is.
- **Iter-RetGen is not a reproduction of the paper's.** Its Table 3 entry does not reproduce from
  TeleRAG's logs (50.6% vs 45.1%), and our round-1 documents overlap the documents in TeleRAG's logs on
  only 68% of identical queries, because the runs behind those logs used a different query or index
  embedding. Ours come from an exact search over TeleRAG's own index.
- **Tuning is tied to nprobe 256.** All choices were made at nprobe 256; A4 and Best do not transfer to
  nprobe 128 for Iter-RetGen.
- **Three splits.** Intervals use a t quantile with 2 degrees of freedom; they are narrow here (at most
  plus or minus 2.5 points for Best), but three splits of one question sample cannot capture variation across samples.

## How to reproduce

See `README.md`: `nohup ./run_all.sh > logs/run_all.log 2>&1 &`, then rerun the same command after any
interruption.
