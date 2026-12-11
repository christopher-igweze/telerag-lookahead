Every number here comes from REPORT.md, paper/main.tex or STATUS.md. Hit rates are test-half means over three datasets (NQ, HotpotQA, TriviaQA) and three train/test splits, at nprobe 256, unless a line says otherwise.

## Glossary (plain-English meaning of every term)

**RAG (retrieval-augmented generation).** Before an AI model answers, it looks up relevant passages in a big library of text and reads them first. Like a student who checks the textbook before answering instead of answering from memory.

**Vector index.** Every passage is turned into a list of numbers (a vector) that captures its meaning, so "find passages about X" becomes "find the nearest vectors". Our index holds about 21 million Wikipedia passages and is 60.1 GiB in total.

**IVF cluster.** IVF (inverted file) means the index is split into groups of similar passages, here 4,096 groups called clusters. Think of a library sorted into 4,096 shelves by topic. The shelves are very uneven: from 0.03 to 171.7 MiB, with a median of 12.1 MiB.

**Centroid.** The "average point" of a cluster, like the label on the shelf. To search, you compare the question with the 4,096 shelf labels first, then only open the closest shelves.

**GPU memory vs CPU memory.** The GPU is the fast chip that runs the AI model; its memory is fast but small and mostly taken by the model. CPU memory (ordinary RAM) is big but searching there is slower. The whole index does not fit on the GPU, so only some clusters can be copied there.

**Prefetching.** Copying data to the fast place before it is asked for. Like a librarian who starts pulling books off the shelf while you are still finishing your question, so they are on the desk when you are done.

**Budget (GiB).** How much GPU memory we allow for prefetched clusters. One GiB is 2 to the power 30 bytes (slightly more than a GB). We tested 1.25, 2.5, 3, 7 and 10 GiB, out of a 60.1 GiB index.

**Query rewrite (q-in and q-out).** Many RAG pipelines let the AI rewrite the question before searching. q-in is the text we have before the rewrite starts (usually the original question); q-out is the rewritten query that is actually used to search. TeleRAG prefetches using q-in while the AI is still writing q-out.

**HyDE.** The AI writes a made-up answer passage and searches with that passage. Long rewrites, so the search query can move far from the question.

**SubQuestion.** The AI splits the question into several smaller questions and searches for each one.

**Iter-RetGen.** Retrieve, answer, then retrieve again using the question plus the previous answer, in rounds. We score rounds 1 and 2.

**Self-RAG.** In TeleRAG's setup it searches with the question itself, so q-out equals q-in. We use it as a control: anything that only helps by guessing the rewrite should do nothing here.

**Hit rate.** The share of the clusters the final search needs (the top 256 for q-out) that were already on the GPU in time. 50% means half the shelves the search needed were already on the desk.

**Oracle.** A cheating predictor that knows q-out in advance and picks the best possible clusters for the budget. It cannot be deployed, but it shows the ceiling. A2a maximizes the number of clusters hit; A2b maximizes the bytes covered.

**Gap closed.** How far a predictor moves from TeleRAG's score toward the oracle's score. 0% means no better than TeleRAG; 100% means as good as the oracle. Formula: (predictor minus TeleRAG) divided by (oracle minus TeleRAG).

**Byte coverage.** Like hit rate, but counting bytes instead of clusters: the share of the needed data, by size, that was already on the GPU. Whatever is not covered must be searched on the CPU.

**nprobe.** How many of the closest clusters a search opens. Our main setting is 256 of the 4,096 clusters; we also checked 128 and 512.

**A1 (TeleRAG's rule).** Rank clusters by how close they are to the original question and fill the budget nearest first, skipping any cluster that does not fit. This is the baseline.

**Streaming re-prediction (A3).** Instead of guessing once at the start, look at the partial rewrite every few tokens (every 4 works best) and update the guess. Like the librarian listening to more of your sentence and changing which books to grab. It only uses text that has already been written.

**Size-aware (A4).** Rank clusters by "chance of being needed per byte" instead of by closeness alone, using hit chances learned from the training questions. Small clusters with a decent chance go first, so more clusters fit in the budget.

**Popularity (A5).** Give a bonus to clusters that were needed often in the training questions.

**Drift (A6).** Learn from training data how the rewrite usually moves away from the question, and predict q-out as q-in plus that typical move.

**Per-question budget (A7).** Give questions with longer predicted rewrites more budget and short ones less, keeping the average the same.

**Best.** The combination: A3's streaming schedule on A6's drift prediction, with A4's size-aware ranking, and A7 switched on or off depending on what the training half prefers.

**Train/test split.** Each dataset's questions are split in half. Anything learned (hit-chance tables, drift, settings) is fitted on the training half, and all reported results are on the other half. We did this for three different random splits.

## Likely questions and answers (anyone can answer; say "good question" and keep it short)

**1. Why a simulation instead of running on a real GPU?**
The question we asked is about prediction: which clusters would already be on the GPU when the rewritten query is ready. That can be computed exactly from the cluster sizes, the budget and the queries, without moving any bytes. TeleRAG published its index metadata, so we could rebuild its setting on a MacBook with an Apple M4. The cost is that we did not time any GPU transfer or search, and we say so plainly.

**2. Why Llama 3.2 3B instead of GPT-3.5 like TeleRAG's logs?**
Streaming re-prediction needs the rewrite token by token, as it is being written. TeleRAG's GPT-3.5 logs only hold the finished rewrites, cut off near 64 tokens, so we ran Llama locally with Ollama and logged every token (12,288 generations). Be careful with one point: TeleRAG sizes its RTX 4090 GPU budgets assuming Llama 3.2 3B sits on the GPU, but its published hit rates come from GPT-3.5 rewrites, so our Llama rewrites are a new condition. To make sure this did not change the problem, we checked the overlap between the question's and the rewrite's top 256 clusters: Llama's numbers (HyDE 70.5 to 72.5) are close to the paper's GPT-3.5 numbers (73.1 to 75.3), so Llama's rewrites drift about as far.

**3. What is the oracle, and why can't you deploy it?**
The oracle picks clusters after seeing the final rewritten query, so it already knows the answer to what we are trying to predict. In real life the clusters must be copied before the rewrite is finished, so it is impossible. We use it only as a ceiling: it tells us how much room for improvement exists at each budget.

**4. Why does size-aware ranking win, and what is the catch?**
Cluster sizes vary from 0.03 to 171.7 MiB, so at a small budget you can fit many small clusters or a few big ones. Ranking by chance of being needed per byte fills the budget with more clusters, which closes 47% of the gap on HyDE, 60% on SubQuestion and 77% on Iter-RetGen at 1.25 GiB. The catch is that hit rate counts clusters, not bytes: Best's byte coverage on HyDE at 1.25 GiB is 26.7% against TeleRAG's 28.5%, and the estimated CPU fallback time is unchanged (47 vs 46 ms). So it only speeds things up if search cost depends on the number of missed clusters rather than missed bytes.

**5. Why is your Iter-RetGen reproduction 50.6% when TeleRAG reports 45.1%?**
Three of the four TeleRAG hit rates we could check matched exactly (HyDE 87.3, SubQuestion 76.4, Self-RAG 31.0), and the same Iter-RetGen log reproduces TeleRAG's overlap table, so the data is right. The paper gives no formula for a hit rate over several rounds, and the repository's rule gives 50.6. We tried other plausible rules (clearing the cache between rounds gives 38.8, always prefetching from the question gives 48.5) and none gives 45.1. So we report the gap honestly and treat our Iter-RetGen numbers as a new condition, not a reproduction.

**6. How does this relate to database buffer pools and caching, like LRU-K or Belady?**
It is the same problem a database buffer pool solves: a small fast memory in front of a big slow one, and you want the pages you will need to be in the fast one. LRU-K decides what to keep by looking at past references, which is reactive; TeleRAG and our predictors fetch clusters before their first use in the current query, which is closer to prefetching. Belady's MIN is the offline optimal cache that knows the future, and our oracle plays the same role: a bound you cannot reach in practice but can measure against.

**7. What does "65 to 80 percent" mean?**
At the smallest budget, 1.25 GiB, there is a gap between TeleRAG's hit rate and the oracle's. Our combined predictor (Best) closes 71% of that gap on HyDE, 65% on SubQuestion and 80% on Iter-RetGen, so "65 to 80 percent" is the range over those three pipelines (it closes 100% on the Self-RAG control). In plain numbers, HyDE goes from 28.5% for TeleRAG to 45.9% for Best, with the oracle at 53.2%.

**8. Did you run everything you proposed?**
Yes. The core experiment was the oracle headroom plus streaming re-prediction (A3) and size-aware ranking (A4); popularity, drift, per-question budgets and the combination were extras, and all of them ran. The whole pipeline, including a 64.5 GB download and about 9 hours of Llama generation, took 10 h 41 min of wall clock on a MacBook with an Apple M4 and 16 GiB of RAM. A rerun of the script now finishes in 5 seconds because it reuses saved results.

**9. So what is the real-world speed-up?**
We did not measure one, and we do not claim one. This is a simulation of which clusters are cached, not a timed GPU run. What we can say is that higher hit rate means fewer clusters to search on the CPU; whether that turns into lower latency depends on whether search time is driven by the number of missed clusters or by missed bytes, and only a GPU implementation can answer that. We did measure that re-ranking costs 0.11 ms and encoding a partial rewrite 11.8 ms on the M4's GPU, well under the roughly 100 ms Llama took to write 4 tokens, so streaming re-prediction is affordable.

**10. Do popularity, drift and per-question budgets help?**
Very little. Popularity changes hit rate by at most 0.1 points. Learned drift closes 2 to 16% of the gap on HyDE and nothing on Iter-RetGen. Per-question budgets change it by minus 3 to plus 4% of the gap, which is noise.

**11. Why does streaming help HyDE but barely help Iter-RetGen?**
Streaming learns from the text as it is written, so it needs a long rewrite. HyDE passages are long, and A3 adds 7.2 to 13.4 points there. Llama's Iter-RetGen answers are only 3 to 4 tokens long, so there is almost nothing to read, and A3 adds only 0.4 to 1.0 points.

**12. How sure are you that the gains are real and not luck?**
Best's gain over TeleRAG holds on every dataset at 1.25 GiB (HyDE 17 to 18 points, SubQuestion 10 to 13, Iter-RetGen 15 to 19). The 95% intervals over the three splits are at most plus or minus 2.5 points. We also ran sanity checks: on Self-RAG, A3 and A6 change hit rate by exactly 0.0, as they must, and no fixed-budget predictor beats an oracle by more than 0.1 point.

**13. What are the main limitations?**
First, it is a simulation, so no transfer or search was timed. Second, hit rate counts clusters, not bytes, and the size-aware gains do not reduce bytes. Third, Llama 3.2 3B stands in for GPT-3.5 and writes longer rewrites (HyDE hits the 256-token cap on 46% of NQ questions), so streaming gains may be smaller with shorter outputs. Fourth, everything was tuned at nprobe 256, and at nprobe 128 Best loses to TeleRAG on Iter-RetGen (69.0% vs 76.1% at 1.25 GiB). Finally, three splits of one question sample cannot show variation across different samples.

**14. What would you do next?**
Implement A3 and A4 inside a real GPU system and measure end-to-end latency, which is the one thing our simulation cannot tell us. That would also settle whether search cost follows missed clusters or missed bytes. We would also learn A4's hit-chance table separately for each nprobe a system serves, since our tuning did not transfer from 256 to 128, and run the encoder on a separate device or the CPU (19.7 ms per encoding here), because sharing the GPU with the LLM slowed generation sharply in development.

**15. How can someone reproduce this?**
All code, settings and result files are on GitHub at https://github.com/christopher-igweze/telerag-lookahead. One script, run_all.sh, runs every stage in order on an Apple silicon Mac and resumes where it left off after any interruption; you just run it again. It downloads TeleRAG's published index data and installs and runs Llama through Ollama automatically.
