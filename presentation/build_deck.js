// Builds presentation/Smarter_Prediction_Lookahead_Retrieval.pptx.
// From the project root:
//   (cd presentation && npm install)          # once
//   .venv/bin/python presentation/crop_figures.py   # HyDE panel of fig1
//   node presentation/build_deck.js
// Look and section order follow the group's earlier deck (Rice_Variety_Classification_v3.pptx):
// cream background, white cards, beige table headers, navy title slide, serif headings.
// Result numbers are read from results/summary.csv and asserted against REPORT.md.
// Speaker notes are the spoken script; presentation/SPEAKER_SCRIPT.md carries the same words.

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const OUT = path.join(__dirname, "Smarter_Prediction_Lookahead_Retrieval.pptx");
const FIG1 = path.join(__dirname, "assets", "fig1_hyde.png");
const TELERAG_FIG = path.join(__dirname, "assets", "telerag_design.png");
const DEMO_REPLAY = path.join(ROOT, "results", "demo", "demo_replay.txt");
const PRESENTERS = ["Victor Obichukwuka Anayo", "Ifeanyi Igweze", "Benjamin Ufedo Adegbe"];
const SHORT = "Anayo, Igweze, Adegbe";
const CODE_URL = "https://github.com/christopher-igweze/telerag-lookahead";

// --- tokens, taken from the rice deck ---
const BG = "F7F4EC", CARD = "FFFDF8", CARD_LINE = "E2D9C6", HEAD_FILL = "EDE6D6", GRID = "C5C3BC";
const INK = "1E2A32", MUTED = "56626B", BLUE = "2E6F95", RUST = "A8432F", GREEN = "3B7A4F";
const NAVY = "1E2A32", CREAM = "F3EEE2", MIST = "C9D3DA", TAN = "D9A27A";
const SERIF = "Georgia", SANS = "Calibri"; // both ship with Office on Windows and Mac

// --- data from results/summary.csv (nprobe 256, mean of 3 datasets x 3 splits) ---
const csv = fs.readFileSync(path.join(ROOT, "results", "summary.csv"), "utf8").trim().split("\n");
const head = csv[0].split(",");
const rows = csv.slice(1).map((l) => Object.fromEntries(l.split(",").map((v, i) => [head[i], v])));
function pct(pipeline, budget, predictor, metric) {
  const r = rows.find((r) => r.pipeline === pipeline && r.dataset === "all" && r.budget_gb === budget &&
    r.nprobe === "256" && r.predictor === predictor && r.metric === metric);
  if (!r) throw new Error(`missing ${pipeline} ${budget} ${predictor} ${metric}`);
  return 100 * Number(r.mean);
}
const f1 = (x) => x.toFixed(1);
const f0 = (x) => Math.round(x).toFixed(0);
const HIT = (p, pred) => pct(p, "1.25", pred, "hit");
const GAP = (p, pred) => pct(p, "1.25", pred, "gap_closed_hit");
const expect = [
  [f1(HIT("hyde", "A1")), "28.5"], [f1(HIT("hyde", "Best")), "45.9"], [f1(HIT("hyde", "A2a")), "53.2"],
  [f1(pct("hyde", "1.25", "Best", "byte_cov")), "26.7"], [f1(pct("hyde", "1.25", "A1", "byte_cov")), "28.5"],
  [f0(GAP("hyde", "Best")), "71"], [f0(GAP("subq", "Best")), "65"], [f0(GAP("iter", "Best")), "80"],
  [f0(GAP("selfrag", "Best")), "100"], [f0(GAP("hyde", "A4")), "47"], [f0(GAP("iter", "A4")), "77"],
];
for (const [got, want] of expect) if (got !== want) throw new Error(`summary.csv gives ${got}, REPORT.md says ${want}`);
const A1 = f1(HIT("hyde", "A1")), BEST = f1(HIT("hyde", "Best")), ORC = f1(HIT("hyde", "A2a"));

// --- deck ---
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Smarter Prediction for Lookahead Retrieval";
pres.author = PRESENTERS.join(", ");
pres.theme = { headFontFace: SERIF, bodyFontFace: SANS };
const W = 13.333, M = 0.89, CW = W - 2 * M;

let totalSeconds = 0, page = 0;
const SCRIPT = []; // feeds presentation/SPEAKER_SCRIPT.md
function notes(s, who, seconds, script, title, label) {
  SCRIPT.push({ who, seconds, script, title, label });
  if (seconds) totalSeconds += seconds;
  s.addNotes(`${who === null ? "Backup slide" : `Speaker: ${PRESENTERS[who]}`}. ` +
    `${seconds ? `About ${seconds} seconds.` : "Not timed."}\n\n${script}`);
}
function footer(s, label) {
  s.addText(`${label} · Smarter Prediction for Lookahead Retrieval · ${SHORT} · COSC 5606`,
    { x: M, y: 7.0, w: CW, h: 0.25, fontFace: SANS, fontSize: 10, color: MUTED, margin: 0 });
}
function slide(title, who, seconds, script, label) {
  const s = pres.addSlide();
  s.background = { color: BG };
  s.addText(title, { x: M, y: 0.55, w: CW, h: 0.65, fontFace: SERIF, fontSize: 30, bold: true, color: INK, margin: 0, valign: "top" });
  const lab = label ?? String(++page);
  footer(s, lab);
  notes(s, who, seconds, script, title, lab);
  return s;
}
function darkSlide(who, seconds, script, title) {
  const s = pres.addSlide();
  s.background = { color: NAVY };
  notes(s, who, seconds, script, title, String(++page));
  return s;
}
function text(s, t, o) {
  s.addText(t, { margin: 0, fontFace: SANS, color: INK, fontSize: 20, valign: "top", ...o });
}
// rice-style card: white rounded box, coloured bold heading, body below
function card(s, x, y, w, h, heading, body, color = INK, o = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: CARD }, line: { color: CARD_LINE, width: 1 } });
  const runs = [];
  if (heading) runs.push({ text: heading, options: { bold: true, color, fontSize: o.headSize ?? 20, breakLine: true } });
  for (const [i, b] of body.entries()) {
    const r = typeof b === "string" ? { text: b, options: {} } : b;
    runs.push({ text: r.text, options: { fontSize: o.bodySize ?? 17, paraSpaceBefore: i === 0 && heading ? 4 : 2, breakLine: i < body.length - 1, ...r.options } });
  }
  text(s, runs, { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: h - 0.3, valign: o.valign ?? "top", paraSpaceAfter: o.gap ?? 6 });
}
const B = (t) => ({ text: t, options: { bold: true } });
const cell = (t, o = {}) => ({ text: t, options: o });
const th = (t, o = {}) => cell(t, { bold: true, fill: { color: HEAD_FILL }, ...o });
function table(s, data, o) {
  s.addTable(data, { fontFace: SANS, fontSize: 16, color: INK, fill: { color: CARD }, valign: "middle",
    margin: [0.04, 0.1, 0.04, 0.1], border: { type: "solid", pt: 0.75, color: GRID }, ...o });
}
function arrow(s, x, y, w) {
  s.addShape(pres.shapes.LINE, { x, y, w, h: 0, line: { color: MUTED, width: 1.5, endArrowType: "triangle" } });
}
function figCaption(s, t, x, y, w) {
  text(s, t, { x, y, w, h: 0.28, fontSize: 11, color: MUTED });
}

// ================= Speaker 1: Victor =================

// 1. Title
{
  const s = darkSlide(0, 15,
    "Good morning. We are Group 13: Victor, Ifeanyi and Benjamin. Our project is about making AI chatbots that look things up " +
    "a little faster. We studied a 2025 system called TeleRAG and asked one question: if it guessed better, how much better could it do?", "Title");
  text(s, "COSC 5606 · DATABASE MANAGEMENT SYSTEMS · FINAL PROJECT", { x: M, y: 1.7, w: CW, h: 0.35, fontSize: 14, color: TAN, charSpacing: 2 });
  text(s, "Smarter Prediction for Lookahead Retrieval", { x: M, y: 2.1, w: 10, h: 1.5, fontFace: SERIF, fontSize: 40, bold: true, color: CREAM });
  text(s, "Can a better guess make AI search faster? A simulation study of TeleRAG", { x: M, y: 3.75, w: CW, h: 0.5, fontSize: 22, color: MIST });
  text(s, PRESENTERS.join("  ·  "), { x: M, y: 4.6, w: CW, h: 0.4, fontSize: 20, color: CREAM });
  text(s, "Group 13 · Instructor: Md Al Maruf · Algoma University, Brampton", { x: M, y: 5.05, w: CW, h: 0.4, fontSize: 18, color: MIST });
  text(s, "December 4, 2026", { x: M, y: 5.5, w: CW, h: 0.4, fontSize: 18, color: MIST });
}

// 2. Introduction and motivation
{
  const s = slide("Introduction and motivation", 0, 40,
    "Many AI chatbots use something called RAG: before answering, they look up facts in a big library of text. " +
    "Many of them first ask the AI to rewrite the question into a better search, and only then search the library. " +
    "The library is big: 60 gigabytes. The fast place to search is the graphics card, the GPU, but it only has room for a small part of it. " +
    "The rest sits in normal memory, where searching is slower. Think of a librarian who starts pulling books off the shelves " +
    "while you are still finishing your question. If they guess the right shelves, you get your answer fast. If not, they have to go back.");
  text(s, [
    { text: "AI chatbots that use RAG (retrieval-augmented generation) look up facts in a large library of text before they answer.", options: { breakLine: true, paraSpaceAfter: 14 } },
    { text: "Many first ask the AI to rewrite the question into a better search, then search the library.", options: { breakLine: true, paraSpaceAfter: 14 } },
    { text: "The library (a vector index) is 60 GiB. The GPU, where search is fast, holds only a small slice. The rest sits in slower CPU memory." },
  ], { x: M, y: 1.55, w: 6.9, h: 4.5, fontSize: 20, paraSpaceAfter: 16 });
  const cx = 8.25, cw = W - M - cx;
  card(s, cx, 1.55, cw, 1.75, "Think of a librarian", ["who starts fetching shelves while you are still finishing your question."], BLUE);
  card(s, cx, 3.5, cw, 1.95, "Why the guess matters", [
    { text: "Right guess: ", options: { bold: true, breakLine: false } }, "fast search on the GPU.",
    { text: "Wrong guess: ", options: { bold: true, breakLine: false } }, "slow search on the CPU."], RUST);
  card(s, cx, 5.65, cw, 1.05, null, [{ text: "Every rewrite gives a few seconds to guess and copy.", options: { italic: true } }], INK, { valign: "middle" });
}

// 3. How TeleRAG works
{
  const s = slide("How TeleRAG works", 0, 45,
    "This is the diagram from the TeleRAG paper. The library is split into 4,096 groups of similar passages, called clusters. " +
    "Step 1: a question arrives. Step 2: while the AI is busy rewriting the question, TeleRAG guesses which clusters the final search will need " +
    "and copies them onto the GPU. It guesses using only the original question. Step 3: the rewritten search runs. Clusters already on the GPU " +
    "are searched fast; the ones it missed are searched on the slower CPU. Our whole project is about step 2: how good can that guess get?");
  const iw = 10.6, ih = iw * 1005 / 2631, ix = (W - iw) / 2;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: M, y: 1.4, w: CW, h: ih + 0.2, rectRadius: 0.08, fill: { color: "FFFFFF" }, line: { color: CARD_LINE, width: 1 } });
  s.addImage({ path: TELERAG_FIG, x: ix, y: 1.5, w: iw, h: ih,
    altText: "TeleRAG design: identify and predict clusters, prefetch them to the GPU during pre-retrieval generation, then search on GPU and CPU" });
  figCaption(s, "Figure 1: TeleRAG's design (Lin et al. [1], Apache 2.0 licence)", M, 1.65 + ih, CW);
  const y = 6.05, w3 = (CW - 0.4) / 3;
  const steps = [["1", "A question arrives."], ["2", "While the AI rewrites it, TeleRAG guesses the clusters and copies them to the GPU."], ["3", "Search: guessed clusters are fast, missed ones go to the CPU."]];
  steps.forEach(([n, t], i) => {
    text(s, [{ text: `${n}  `, options: { bold: true, color: i === 1 ? RUST : BLUE, fontSize: 20 } }, { text: t, options: { fontSize: 15, bold: i === 1 } }],
      { x: M + i * (w3 + 0.2), y, w: w3, h: 0.8 });
  });
}

// 4. Problem statement and objectives
{
  const s = slide("Problem statement and objectives", 0, 40,
    "Here is the problem. With a small GPU budget, 1.25 gigabytes, TeleRAG's guess finds only 28.5 percent of the clusters the search ends up needing. " +
    "A perfect guess, made by someone who already knows the final search, would find 53.2 percent with the same memory. That is a big gap. " +
    "So we asked three questions. One: how much room is there to improve? Two: which smarter guessing ideas close that gap? " +
    "Three: does it hold across different chatbot designs, datasets and memory sizes? The hard part is that the guess must be made before " +
    "the rewritten search exists, and clusters come in very different sizes.");
  text(s, [B("Task: "), { text: "measure how close smarter guessing can get to a perfect guess when GPU memory is small." }],
    { x: M, y: 1.4, w: CW, h: 0.45, fontSize: 20 });
  const cw = (CW - 0.3) / 2;
  card(s, M, 2.05, cw, 2.95, "Research questions", [
    { text: "RQ1 ", options: { bold: true, breakLine: false } }, "How much room is there to improve?",
    { text: "RQ2 ", options: { bold: true, breakLine: false } }, "Which smarter guesses close the gap?",
    { text: "RQ3 ", options: { bold: true, breakLine: false } }, "Does it hold across chatbot designs, datasets and memory sizes?"], BLUE);
  card(s, M + cw + 0.3, 2.05, cw, 2.95, "Key challenges", [
    "The final search is unknown while we guess",
    "Clusters differ in size: 0.03 to 172 MiB",
    "Only what is known before the rewrite ends may be used"], RUST);
  card(s, M, 5.2, CW, 1.45, null, [
    { text: "Today: ", options: { bold: true, color: RUST, fontSize: 22, breakLine: false } },
    { text: `TeleRAG's guess finds ${A1}% of the clusters the search needs. A perfect guess finds ${ORC}%.`, options: { fontSize: 22 } },
    { text: "Same GPU memory: 1.25 GiB. HyDE chatbot design, average of 3 datasets.", options: { fontSize: 14, color: MUTED } }], INK, { valign: "middle" });
}

// 5. Literature review
{
  const s = slide("Literature review and related work", 0, 40,
    "TeleRAG is part of a long line of work on keeping the right data close before it is needed. Belady, in 1966, described the perfect cache: " +
    "throw out whatever is needed furthest in the future. It needs to know the future, which is exactly what our perfect-guess baseline does. " +
    "Database buffer pools, like LRU-K from SIGMOD 1993, keep pages that were used recently, but they only react after a page is used. " +
    "Learned prefetchers predict memory accesses from history. Rummy moves the same kind of clusters to the GPU, but only after the real search is known. " +
    "RAGCache, PipeRAG and RaLMSpec speed up other parts of RAG. TeleRAG is the one that guesses ahead, and nobody had measured how good that guess can get. Ifeanyi will now show how we tested it.");
  const data = [
    [th("Study"), th("Approach"), th("Difference from TeleRAG")],
    [cell("Belady 1966 [2]"), cell("Perfect cache: evict what is needed furthest ahead"), cell("Needs the future; our perfect guess plays this role")],
    [cell("LRU-K, SIGMOD 1993 [3]"), cell("Database buffer pool keeps recently reused pages"), cell("Reacts after a use; TeleRAG fetches before first use")],
    [cell("Hashemi et al. 2018 [4]"), cell("Neural network learns memory access patterns"), cell("Needs long history; TeleRAG uses the question")],
    [cell("Rummy, NSDI 2024 [5]"), cell("Streams index clusters to the GPU"), cell("Starts only once the real search is known")],
    [cell("RAGCache [6], PipeRAG [7]"), cell("Cache AI document states; overlap search and writing"), cell("Speed up the steps around search")],
    [cell("RaLMSpec, ICML 2024 [8]"), cell("Guesses search results, then checks them"), cell("Must undo wrong guesses; TeleRAG falls back to CPU")],
  ];
  table(s, data, { x: M, y: 1.4, w: CW, colW: [3.0, 4.6, CW - 7.6], rowH: 0.6, fontSize: 15 });
  text(s, [{ text: "Our motivation: ", options: { bold: true } }, { text: "TeleRAG guesses which clusters to copy, but nobody has measured how good that guess can get." }],
    { x: M, y: 6.05, w: CW, h: 0.8, fontSize: 19 });
}

// ================= Speaker 2: Ifeanyi =================

// 6. Data and setup
{
  const s = slide("Data and experimental setup", 1, 35,
    "Thanks Victor. For a fair comparison we used TeleRAG's own library: 21 million Wikipedia passages in 4,096 clusters, 60 gigabytes. " +
    "We used the same 3,072 questions TeleRAG tested, from three well-known question datasets. For the AI that rewrites questions we ran " +
    "Llama 3.2, a small model, on our own laptop, and saved every rewrite word by word, 12,288 of them, so we can replay exactly what was known at each moment. " +
    "We tested four chatbot designs, shown on the right, and five GPU memory sizes from 1.25 to 10 gigabytes.");
  text(s, [
    B("Library: "), { text: "TeleRAG's own index, 21 million Wikipedia passages in 4,096 clusters (60 GiB)", options: { breakLine: true, paraSpaceAfter: 10 } },
    B("Questions: "), { text: "3,072, from NQ, HotpotQA and TriviaQA (TeleRAG's own)", options: { breakLine: true, paraSpaceAfter: 10 } },
    B("Rewriting AI: "), { text: "Llama 3.2 3B on our laptop; every rewrite saved word by word (12,288)", options: { breakLine: true, paraSpaceAfter: 10 } },
    B("GPU memory: "), { text: "5 sizes, 1.25 to 10 GiB", options: { breakLine: true, paraSpaceAfter: 10 } },
    B("Computer: "), { text: "Apple M4, 16 GiB; the full run took 10 h 41 min" },
  ], { x: M, y: 1.5, w: 6.7, h: 5.0, fontSize: 19, paraSpaceAfter: 12 });
  const cx = 7.95, cw = W - M - cx;
  card(s, cx, 1.5, cw, 4.2, "Four chatbot designs we tested", [
    { text: "HyDE: ", options: { bold: true, breakLine: false } }, "writes a fake answer, then searches with it",
    { text: "SubQuestion: ", options: { bold: true, breakLine: false } }, "splits the question into smaller ones",
    { text: "Iter-RetGen: ", options: { bold: true, breakLine: false } }, "answers, then searches again with its answer",
    { text: "Self-RAG: ", options: { bold: true, breakLine: false } }, "searches with the question as is (our control)"], BLUE, { bodySize: 17 });
}

// 7. Prediction methods and why
{
  const s = slide("Guessing methods and why we chose them", 1, 45,
    "These are the guessing methods we compared. TeleRAG's own guess is our baseline: copy the clusters closest to the original question. " +
    "The perfect guess knows the final search in advance; it cannot be used in real life, but it tells us the ceiling. " +
    "Our core experiment tested two ideas. Streaming: re-guess every 4 words as the rewrite appears, because the rewrite tells us where the search is heading. " +
    "Size-aware: prefer small clusters that are likely to be needed, so more of them fit in the same memory. " +
    "In our proposal feedback we were asked to pick a core experiment and keep the rest as extras. We did, and because the simulation runs on a laptop, " +
    "we also ran all the extras: popularity, drift, per-question budgets, and Best, which combines the ideas.");
  const cw = (CW - 0.3) / 2, ch = 1.95;
  card(s, M, 1.45, cw, ch, "TeleRAG's guess (baseline, A1)", [B("What: "), "copy the clusters closest to the original question.", B("Why: "), "the method we try to beat."].reduce(pair, []), BLUE);
  card(s, M + cw + 0.3, 1.45, cw, ch, "Perfect guess (oracle, A2)", [B("What: "), "knows the final search, picks the best clusters that fit.", B("Why: "), "the ceiling; not usable in real life."].reduce(pair, []), GREEN);
  card(s, M, 1.45 + ch + 0.2, cw, ch, "Streaming (core, A3)", [B("What: "), "re-guess every 4 words as the rewrite appears.", B("Why: "), "the rewrite shows where the search is heading."].reduce(pair, []), RUST);
  card(s, M + cw + 0.3, 1.45 + ch + 0.2, cw, ch, "Size-aware (core, A4)", [B("What: "), "prefer small clusters that are likely needed.", B("Why: "), "more clusters fit in the same memory."].reduce(pair, []), RUST);
  text(s, [{ text: "Extras: ", options: { bold: true } }, { text: "popularity (A5), drift (A6), per-question budgets (A7), and Best, all ideas combined. We ran the core and every extra." }],
    { x: M, y: 5.8, w: CW, h: 0.8, fontSize: 18 });
}
// joins [label, text, label, text] runs into two lines: "What: ..." and "Why: ..."
function pair(acc, r, i) {
  const run = typeof r === "string" ? { text: r, options: { breakLine: i === 1 } } : { text: r.text, options: { ...r.options, breakLine: false } };
  acc.push(run);
  return acc;
}

// 8. Workflow and evaluation
{
  const s = slide("Workflow and how we score it", 1, 40,
    "This is our own version of the pipeline. A question goes in, the AI rewrites it, and we replay that rewrite word by word. " +
    "At each point the guessing method picks clusters. We do not use a real GPU: we simulate the copy by checking which clusters fit in the memory budget. " +
    "Then the search runs with the finished rewrite, and we score the guess. Hit rate is the share of the clusters the search needs that were already on the GPU. " +
    "Gap closed says how much of the distance from TeleRAG to the perfect guess we covered: zero means no better than TeleRAG, 100 means perfect. " +
    "Methods that learn are trained on half the questions and tested on the other half, three times.");
  const steps = [
    ["Question", "3,072 questions", "DCE8F0"], ["AI rewrite", "saved word by word", "E3ECE0"], ["Guess", "pick clusters", "F6DFD2"],
    ["Copy", "simulated, fill the budget", "EFE6D2"], ["Search", "top 256 clusters", "E7E1EF"], ["Score", "hit rate vs perfect", "F4EBCF"],
  ];
  const bw = 1.62, gap = (CW - steps.length * bw) / (steps.length - 1), by = 1.55, bh = 1.25;
  steps.forEach(([t, d, fill], i) => {
    const x = M + i * (bw + gap);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: by, w: bw, h: bh, rectRadius: 0.08, fill: { color: fill }, line: { color: i === 2 ? RUST : "BDB8AB", width: i === 2 ? 2 : 0.75 } });
    text(s, [{ text: t, options: { bold: true, fontSize: 17, breakLine: true } }, { text: d, options: { fontSize: 13, color: MUTED } }],
      { x: x + 0.08, y: by, w: bw - 0.16, h: bh, align: "center", valign: "middle" });
    if (i < steps.length - 1) arrow(s, x + bw + 0.04, by + bh / 2, gap - 0.08);
  });
  const gx = M + 2 * (bw + gap);
  text(s, "WHAT WE CHANGE", { x: gx - 0.2, y: by + bh + 0.08, w: bw + 0.4, h: 0.3, fontSize: 12, bold: true, color: RUST, align: "center", charSpacing: 1 });
  figCaption(s, "Figure 2: Our experiment, the same steps as TeleRAG with the guess swapped and the GPU copy simulated", M, by + bh + 0.42, CW);
  text(s, [
    B("Hit rate: "), { text: "share of the clusters the search needs that were already on the GPU.", options: { breakLine: true, paraSpaceAfter: 10 } },
    B("Gap closed: "), { text: "how much of the distance from TeleRAG to the perfect guess a method covers. 0% = no better, 100% = perfect.", options: { breakLine: true, paraSpaceAfter: 10 } },
    B("Fair test: "), { text: "learned methods train on half the questions and are tested on the other half, 3 times." },
  ], { x: M, y: 3.75, w: 7.6, h: 2.9, fontSize: 18, paraSpaceAfter: 10 });
  card(s, 8.85, 3.85, W - M - 8.85, 1.7, "Gap closed", [{ text: "(method - TeleRAG) / (perfect - TeleRAG)", options: { fontFace: "Consolas", fontSize: 15 } }], INK, { valign: "middle" });
}

// 9. Check: we reproduce TeleRAG
{
  const s = slide("Check: our code reproduces TeleRAG's results", 1, 25,
    "Before trusting our own numbers, we checked that our code gives the same results as the TeleRAG paper on TeleRAG's own data. " +
    "Three of the four hit rates match exactly, and six figures on how much the question and the rewrite share the same clusters match to within 0.2 points. The one difference is Iter-RetGen: " +
    "50.6 against 45.1. The paper never says how it averages over several search rounds; TeleRAG's own code gives 50.6.");
  const N = (t, o = {}) => cell(t, { align: "right", ...o });
  const miss = { color: RUST, bold: true };
  const data = [
    [th("TeleRAG result we recomputed"), th("Ours", { align: "right" }), th("Paper", { align: "right" })],
    [cell("Hit rate, HyDE, 7 GB"), N("87.3%"), N("87.3%")],
    [cell("Hit rate, SubQuestion, 7 GB"), N("76.4%"), N("76.4%")],
    [cell("Hit rate, Self-RAG, 1.25 GB"), N("31.0%"), N("31.0%")],
    [cell("Hit rate, Iter-RetGen, 2.5 GB", miss), N("50.6%", miss), N("45.1%", miss)],
    [cell("Query overlap, 6 figures"), N("within 0.2"), N("points")],
  ];
  table(s, data, { x: M, y: 1.5, w: 7.4, colW: [4.4, 1.5, 1.5], rowH: 0.55, fontSize: 17 });
  card(s, 8.6, 1.5, W - M - 8.6, 3.3, "Why Iter-RetGen differs", [
    "The paper does not say how it averages over several search rounds.",
    "TeleRAG's own code gives 50.6% on its own data."], RUST);
  text(s, [B("Verdict: "), { text: "our simulator matches TeleRAG, so the new results rest on the same ground." }], { x: M, y: 5.2, w: CW, h: 0.5, fontSize: 20 });
}

// 10. Results
{
  const s = slide("Results: smarter guessing closes most of the gap", 1, 50,
    `This is the main result, for HyDE. The blue line is TeleRAG, the dashed green line is the perfect guess, and orange is Best, our combined method. ` +
    `At the smallest memory size, Best raises the hit rate from ${A1} to ${BEST} percent; the perfect guess reaches ${ORC}. ` +
    `Measured as gap closed, Best covers ${f0(GAP("hyde", "Best"))} percent of the distance on HyDE, ${f0(GAP("subq", "Best"))} on SubQuestion, ` +
    `${f0(GAP("iter", "Best"))} on Iter-RetGen, and all of it on Self-RAG. It holds on every dataset, and repeating with different splits moves it by at most 2.5 points. Benjamin will explain what drives this and show the demo.`);
  const iw = 6.3, ih = iw * 497 / 720;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: M, y: 1.4, w: iw + 0.3, h: ih + 0.3, rectRadius: 0.08, fill: { color: "FFFFFF" }, line: { color: CARD_LINE, width: 1 } });
  s.addImage({ path: FIG1, x: M + 0.15, y: 1.55, w: iw, h: ih, altText: "HyDE hit rate against GPU memory: TeleRAG, Best and the perfect guess" });
  figCaption(s, "Figure 3: Hit rate vs GPU memory, HyDE, average of 3 datasets x 3 splits", M, 1.75 + ih, iw + 0.3);
  const rx = 7.75, rw = W - M - rx;
  text(s, "65 to 80%", { x: rx, y: 1.45, w: rw, h: 0.9, fontFace: SERIF, fontSize: 48, bold: true, color: RUST });
  text(s, "of the gap to a perfect guess is closed by Best (100% on Self-RAG)", { x: rx, y: 2.35, w: rw, h: 0.75, fontSize: 18 });
  const kv = [["TeleRAG", A1], ["Best (ours)", BEST], ["Perfect guess", ORC]];
  kv.forEach(([k, v], i) => {
    const y = 3.35 + i * 0.85;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: rx, y, w: rw, h: 0.7, rectRadius: 0.06, fill: { color: CARD }, line: { color: i === 1 ? RUST : CARD_LINE, width: i === 1 ? 1.5 : 1 } });
    text(s, k, { x: rx + 0.2, y, w: 2.6, h: 0.7, fontSize: 20, valign: "middle", bold: i === 1 });
    text(s, `${v}%`, { x: rx + 2.6, y, w: rw - 2.8, h: 0.7, fontSize: 22, valign: "middle", align: "right", bold: true, color: i === 1 ? RUST : INK });
  });
  text(s, "Hit rate at 1.25 GiB, HyDE. Holds on every dataset; splits move it by at most 2.5 points.", { x: rx, y: 5.95, w: rw, h: 0.7, fontSize: 14, color: MUTED });
}

// ================= Speaker 3: Benjamin =================

// 11. Comparative analysis
{
  const s = slide("Comparative analysis: which idea does the work?", 2, 45,
    "Thanks Ifeanyi. Which idea matters most? This table shows how much of the gap each method closes on its own. " +
    "Size-aware is the biggest single win, 47 to 77 percent. Streaming helps when the rewrite is long, like HyDE's fake answers, " +
    "but on Iter-RetGen Llama's answers are only 3 or 4 words, so there is nothing to stream. The extras add little or nothing. " +
    "One honest catch: size-aware wins by caching more, smaller clusters. The share of bytes it caches does not go up. " +
    "So if search time depends on bytes rather than clusters, the gain shrinks.");
  const pipes = ["hyde", "subq", "iter"];
  const names = [["A3", "Streaming"], ["A4", "Size-aware"], ["A5", "Popularity"], ["A6", "Drift"], ["A7", "Per-question"], ["Best", "Best (combined)"]];
  const data = [[th("Method"), th("HyDE", { align: "right" }), th("SubQ", { align: "right" }), th("Iter", { align: "right" })]];
  for (const [p, n] of names) {
    const o = p === "Best" ? { bold: true, color: RUST } : p === "A4" ? { bold: true } : {};
    data.push([cell(n, o), ...pipes.map((q) => cell(`${f0(GAP(q, p))}%`, { align: "right", ...o }))]);
  }
  table(s, data, { x: M, y: 1.45, w: 6.2, colW: [2.6, 1.2, 1.2, 1.2], rowH: 0.55, fontSize: 17 });
  figCaption(s, "Share of the gap closed at 1.25 GiB, average of 3 datasets x 3 splits", M, 1.55 + 7 * 0.55, 6.2);
  const rx = 7.45, rw = W - M - rx;
  text(s, [
    B("Size-aware: "), { text: "the biggest single win.", options: { breakLine: true, paraSpaceAfter: 8 } },
    B("Streaming: "), { text: "helps when the rewrite is long (HyDE).", options: { breakLine: true, paraSpaceAfter: 8 } },
    B("Extras: "), { text: "little or nothing." },
  ], { x: rx, y: 1.45, w: rw, h: 2.0, fontSize: 18, paraSpaceAfter: 8 });
  card(s, rx, 3.55, rw, 2.75, "The catch", [
    "Size-aware caches more, smaller clusters.",
    `Bytes cached do not improve: Best ${f1(pct("hyde", "1.25", "Best", "byte_cov"))}% vs TeleRAG ${f1(pct("hyde", "1.25", "A1", "byte_cov"))}%.`,
    "If search time depends on bytes, the gain shrinks."], RUST);
}

// 12. Head to head with TeleRAG (results/telerag_comparison.csv and telerag_overhead.csv, Stage 10)
{
  const load = (f) => {
    const l = fs.readFileSync(path.join(ROOT, "results", f), "utf8").trim().split("\n");
    const h = l[0].split(",");
    return l.slice(1).map((x) => Object.fromEntries(x.split(",").map((v, i) => [h[i], v])));
  };
  const cmp = load("telerag_comparison.csv"), ovh = load("telerag_overhead.csv");
  const C = (p, b, pred, m) => {
    const r = cmp.find((r) => r.pipeline === p && r.budget_gb === b && r.predictor === pred);
    if (!r) throw new Error(`telerag_comparison.csv: missing ${p} ${b} ${pred}`);
    return Number(r[m]);
  };
  const O = (p, m) => Number(ovh.find((r) => r.pipeline === p)[m]);
  // the paper (Tables III and IV) quotes these; fail the build if the data moved
  for (const [got, want] of [[f1(C("hyde", "7.0", "A1", "est_retrieval_ms")), "8.5"], [f1(C("hyde", "7.0", "Best", "est_retrieval_ms")), "2.7"],
    [f1(C("iter", "1.25", "Best", "est_retrieval_ms")), "77.1"], [f0(O("hyde", "extra_encode_gpu_ms")), "483"], [f1(O("hyde", "gpu_share_of_window_pct")), "10.1"], [f1(O("hyde", "cpu_share_of_window_pct")), "16.9"]])
    if (got !== want) throw new Error(`telerag csv gives ${got}, paper says ${want}`);
  const s = slide("Head to head with TeleRAG: speed, memory, overhead", 2, 50,
    "How does Best compare with TeleRAG in practice? Here they are side by side, at the same GPU memory. " +
    `Best always hits more clusters. But on estimated search time, at small memory it is no faster: on HyDE at 1.25 GiB it is ${f1(C("hyde", "1.25", "Best", "est_retrieval_ms"))} against ${f1(C("hyde", "1.25", "A1", "est_retrieval_ms"))} milliseconds, because it caches many small clusters and leaves the big ones. ` +
    `With more memory it pulls ahead: on HyDE at 7 GiB it cuts the estimated search from ${f1(C("hyde", "7.0", "A1", "est_retrieval_ms"))} to ${f1(C("hyde", "7.0", "Best", "est_retrieval_ms"))} milliseconds. ` +
    `Memory is the same by design, and Best reaches TeleRAG's hit rates with less of it. The overhead is compute: Best re-reads the rewrite every 4 tokens, about ${f0(O("hyde", "extra_calls"))} extra encodings per HyDE question. ` +
    `That is about ${f0(O("hyde", "gpu_share_of_window_pct"))} percent of the time the AI spends writing on the GPU, or ${f0(O("hyde", "cpu_share_of_window_pct"))} percent on the CPU, and it runs while the AI writes, so it adds no wait. ` +
    "It also needs the AI's words as they stream, where TeleRAG only needs the question. The search times are estimates, as we explain under limitations.");
  const rowsT = [["hyde", "HyDE"], ["subq", "SubQuestion"], ["iter", "Iter-RetGen"]].flatMap(([p, n]) => [["1.25", "1.25"], ["7.0", "7"]].map(([b, bl], i) => [p, i ? "" : n, b, bl]));
  const data = [[th("Pipeline"), th("GiB", { align: "right" }), th("Hit T", { align: "right" }), th("Hit B", { align: "right" }), th("Scan T", { align: "right" }), th("Scan B", { align: "right" })]];
  for (const [p, n, b, bl] of rowsT) {
    const st = C(p, b, "A1", "est_retrieval_ms"), sb = C(p, b, "Best", "est_retrieval_ms");
    const win = { bold: true, color: GREEN }, lose = { color: RUST };
    data.push([cell(n), cell(bl, { align: "right" }),
      cell(`${f1(C(p, b, "A1", "hit_pct"))}%`, { align: "right" }), cell(`${f1(C(p, b, "Best", "hit_pct"))}%`, { align: "right", ...win }),
      cell(f1(st), { align: "right" }), cell(f1(sb), { align: "right", ...(sb < st - 0.5 ? win : sb > st + 0.5 ? lose : {}) })]);
  }
  table(s, data, { x: M, y: 1.45, w: 6.9, colW: [1.9, 0.8, 1.05, 1.05, 1.05, 1.05], rowH: 0.5, fontSize: 16 });
  figCaption(s, "T = TeleRAG, B = Best, same GPU memory. Scan = estimated search time left over (ms), nprobe 256", M, 1.55 + 7 * 0.5, 6.9);
  const rx = M + 7.2, rw = W - M - rx;
  card(s, rx, 1.45, rw, 1.45, "Memory", ["Same budget by design.", `Best at 2.5 GiB (${f1(C("hyde", "2.5", "Best", "hit_pct"))}%) beats TeleRAG at 3 GiB (${f1(pct("hyde", "3.0", "A1", "hit"))}%) on HyDE.`], GREEN, { bodySize: 15, headSize: 17, gap: 3 });
  card(s, rx, 3.0, rw, 3.5, "Overhead (HyDE, per question)", [
    `${f0(O("hyde", "extra_calls"))} extra encodings; TeleRAG needs 1.`,
    `${f0(O("hyde", "gpu_share_of_window_pct"))}% of the writing time on the GPU, ${f0(O("hyde", "cpu_share_of_window_pct"))}% on the CPU. Runs while the AI writes.`,
    "Needs the AI's words as they stream.",
    "Trained once, offline. TeleRAG: no training."], BLUE, { bodySize: 15, headSize: 17, gap: 3 });
}

// 13. Demonstration
{
  const s = slide("Demonstration", 2, 0,
    "About 90 seconds, run live in a terminal. In the project folder run: python src/demo.py (a replay, needs no internet; it switches to the project's .venv by itself). " +
    "Make the terminal at least 100 columns wide at a large font, and run it directly, not through a pipe. " +
    "Say: this replays one saved rewrite word by word. Watch the rewrite appear, and watch Best's guess improve as words arrive while TeleRAG's stays fixed. " +
    "At the end, the table shows each method's hit rate on this question: TeleRAG 28.5, Best 46.1, perfect 53.5, so Best closes 70 percent of the gap here, " +
    "close to the 71 percent average. If the terminal fails, skip to backup slide B1, which shows the same table.");
  text(s, [
    { text: "1  ", options: { bold: true, color: BLUE } }, { text: "Run ", options: {} }, { text: "python src/demo.py", options: { fontFace: "Consolas", bold: true, breakLine: true, paraSpaceAfter: 14 } },
    { text: "2  ", options: { bold: true, color: BLUE } }, { text: "Watch the rewrite stream in, word by word, and Best's guess improve while TeleRAG's stays fixed", options: { breakLine: true, paraSpaceAfter: 14 } },
    { text: "3  ", options: { bold: true, color: BLUE } }, { text: "Final table: each method's hit rate on this one question" },
  ], { x: M, y: 1.5, w: 5.6, h: 4.6, fontSize: 20, paraSpaceAfter: 18 });
  const lines = fs.readFileSync(DEMO_REPLAY, "utf8").trimEnd().split("\n");
  const t = lines.findIndex((l) => /^Predictor\s+Clusters\s+GiB used\s+Hit rate/.test(l));
  if (t < 0) throw new Error("demo_replay.txt: no final table; update the excerpt rule");
  const tx = 6.75, tw = W - M - tx;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: tx, y: 1.5, w: tw, h: 3.4, rectRadius: 0.08, fill: { color: NAVY }, line: { color: NAVY } });
  text(s, lines.slice(t, t + 7).join("\n"), { x: tx + 0.25, y: 1.7, w: tw - 0.5, h: 3.0, fontFace: "Consolas", fontSize: 14, color: CREAM });
  figCaption(s, "Figure 4: Demo output for one NQ question (results/demo/demo_replay.txt)", tx, 5.0, tw);
}

// 14. Discussion, limitations, future work
{
  const s = slide("Discussion, limitations and future work", 2, 35,
    "What does this mean? There is real room to improve TeleRAG's guess, and two simple ideas capture most of it. " +
    "Strengths: our code reproduces TeleRAG's numbers, the tests are fair, and everything runs on a laptop with public code. " +
    "Limitations: we had no GPU, so it is a simulation; search times are estimates, not measurements, and we cannot claim a real speedup. We count clusters, not bytes. We used a smaller AI than TeleRAG did. " +
    "And we tuned everything at one search depth. Next, we would run it on a real GPU and time it, and build a guess that counts bytes.");
  text(s, [B("Key implication: "), { text: "TeleRAG's guess has real headroom, and two simple ideas capture most of it." }], { x: M, y: 1.4, w: CW, h: 0.5, fontSize: 20 });
  const cw = (CW - 0.6) / 3, cy = 2.2, ch = 3.4;
  card(s, M, cy, cw, ch, "Strengths", ["Reproduces TeleRAG's numbers", "Fair train and test splits", "Runs on a laptop; code is public"], GREEN, { bodySize: 19, gap: 12 });
  card(s, M + cw + 0.3, cy, cw, ch, "Limitations", ["No GPU: times estimated, not measured", "Counts clusters, not bytes", "Smaller AI than TeleRAG (Llama 3.2 3B)", "Tuned at one search depth"], RUST, { bodySize: 19, gap: 12 });
  card(s, M + 2 * (cw + 0.3), cy, cw, ch, "Future work", ["Run on a real GPU and time it", "A guess that counts bytes", "Do the re-guessing on a separate chip"], BLUE, { bodySize: 19, gap: 12 });
}

// 15. Conclusion
{
  const s = slide("Conclusion", 2, 30,
    `To answer our questions. One: there is a lot of room. A perfect guess nearly doubles TeleRAG's hit rate at small memory, ${A1} to ${ORC} percent. ` +
    "Two: smarter guessing, mainly size-aware and streaming, closes 65 to 80 percent of that gap. Three: it holds on every chatbot design and dataset we tried. " +
    "The lesson: a cluster found is not a byte saved, so the best guess depends on what really drives search time. Thank you.");
  const data = [
    [cell("RQ1: room to improve", { bold: true }), cell(`Large: a perfect guess nearly doubles TeleRAG (${A1}% to ${ORC}%)`)],
    [cell("RQ2: what closes it", { bold: true }), cell("Size-aware and streaming; Best closes 65 to 80% of the gap")],
    [cell("RQ3: does it hold", { bold: true }), cell("Yes, on all 4 designs and 3 datasets at our main setting")],
    [cell("Lesson learned", { bold: true }), cell("A cluster found is not a byte saved")],
    [cell("Code", { bold: true }), cell(CODE_URL, { hyperlink: { url: CODE_URL }, color: BLUE })],
  ];
  table(s, data, { x: M, y: 1.5, w: CW, colW: [3.4, CW - 3.4], rowH: 0.7, fontSize: 19, border: [{ type: "none" }, { type: "none" }, { type: "solid", pt: 0.75, color: GRID }, { type: "none" }], fill: { color: BG } });
}

// 16. References
{
  const s = slide("References", null, 0, "Show only if asked.");
  const refs = [
    "C.-Y. Lin et al., \"TeleRAG: Efficient retrieval-augmented generation inference with lookahead retrieval,\" in Proc. MLSys, 2026.",
    "L. A. Belady, \"A study of replacement algorithms for a virtual-storage computer,\" IBM Systems Journal, vol. 5, no. 2, 1966.",
    "E. J. O'Neil, P. E. O'Neil and G. Weikum, \"The LRU-K page replacement algorithm for database disk buffering,\" in Proc. ACM SIGMOD, 1993.",
    "M. Hashemi et al., \"Learning memory access patterns,\" in Proc. ICML, PMLR 80, 2018.",
    "Z. Zhang et al., \"Fast vector query processing for large datasets beyond GPU memory with reordered pipelining,\" in Proc. USENIX NSDI, 2024.",
    "C. Jin et al., \"RAGCache: Efficient knowledge caching for retrieval-augmented generation,\" ACM Trans. Computer Systems, vol. 44, no. 1, 2026.",
    "W. Jiang et al., \"PipeRAG: Fast retrieval-augmented generation via adaptive pipeline parallelism,\" in Proc. ACM KDD, 2025.",
    "Z. Zhang et al., \"Accelerating iterative retrieval-augmented language model serving with speculation,\" in Proc. ICML, PMLR 235, 2024.",
    "P. Lewis et al., \"Retrieval-augmented generation for knowledge-intensive NLP tasks,\" in Proc. NeurIPS, 2020.",
    "L. Gao et al., \"Precise zero-shot dense retrieval without relevance labels,\" in Proc. ACL, 2023.",
    "G. Izacard et al., \"Unsupervised dense information retrieval with contrastive learning,\" TMLR, 2022.",
    "A. Grattafiori et al., \"The Llama 3 herd of models,\" 2024.",
  ];
  text(s, refs.map((r, i) => ({ text: `[${i + 1}] ${r}`, options: { breakLine: i < refs.length - 1, paraSpaceAfter: 3 } })),
    { x: M, y: 1.35, w: CW, h: 4.9, fontSize: 13 });
  text(s, "AI use: Claude (Anthropic) helped write the code, slides and report. All results come from our public code and logs.",
    { x: M, y: 6.4, w: CW, h: 0.4, fontSize: 11, color: MUTED, italic: true });
}

// 17. Questions
{
  const s = darkSlide(2, 0, "Invite questions. Use the likely questions and answers at the end of this script.", "Questions and discussion");
  text(s, "Questions and discussion", { x: M, y: 2.6, w: CW, h: 0.9, fontFace: SERIF, fontSize: 40, bold: true, color: CREAM });
  text(s, "Thank you for listening", { x: M, y: 3.55, w: CW, h: 0.5, fontSize: 22, color: MIST });
  text(s, PRESENTERS.join("  ·  "), { x: M, y: 4.2, w: CW, h: 0.4, fontSize: 18, color: MIST });
  text(s, CODE_URL, { x: M, y: 4.65, w: CW, h: 0.4, fontSize: 16, color: TAN, hyperlink: { url: CODE_URL } });
}

// ================= Backup =================

// B1. Demo output
{
  const s = slide("Backup: demo output", null, 0,
    "Show this if the live demo cannot run. For this one NQ question, TeleRAG's fixed guess finds 28.5 percent of the clusters the search needs. " +
    "Best, re-guessing every 4 words with size awareness, ends at 46.1 percent, against 53.5 for the perfect guess: 70 percent of the gap, close to the 71 percent average.", "B1");
  const lines = fs.readFileSync(DEMO_REPLAY, "utf8").trimEnd().split("\n");
  const q = lines.findIndex((l) => l.startsWith("Question"));
  const t = lines.findIndex((l) => /^Predictor\s+Clusters\s+GiB used\s+Hit rate/.test(l));
  if (q < 0 || t < 0) throw new Error("demo_replay.txt: no Question line or final table; update the excerpt rule");
  const excerpt = [...lines.slice(q, q + 2), "", ...lines.slice(t)].join("\n");
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: M, y: 1.4, w: CW, h: 4.9, rectRadius: 0.08, fill: { color: NAVY }, line: { color: NAVY } });
  text(s, excerpt, { x: M + 0.3, y: 1.6, w: CW - 0.6, h: 4.5, fontFace: "Consolas", fontSize: 15, color: CREAM });
}

// B2. Every method
{
  const s = slide("Backup: every guessing method", null, 0,
    "Reference table of all methods. A4 to A7 and Best are trained on half the questions and tested on the other half.", "B2");
  const data = [
    [th("Method"), th("How it picks clusters"), th("Role")],
    [cell("A1 TeleRAG"), cell("closest to the original question, nearest first"), cell("baseline")],
    [cell("A2a, A2b perfect guess"), cell("knows the final search: most clusters / most bytes"), cell("ceiling")],
    [cell("A3 streaming"), cell("re-guess every 4 words from the partial rewrite"), cell("core")],
    [cell("A4 size-aware"), cell("learned chance of being needed, per byte"), cell("core")],
    [cell("A5 popularity"), cell("A1 plus how often a cluster was needed in training"), cell("extra")],
    [cell("A6 drift"), cell("predicts where the rewrite will move (ridge regression)"), cell("extra")],
    [cell("A7 per-question"), cell("more memory for questions with longer rewrites"), cell("extra")],
    [cell("Best"), cell("A3's timing, A6's drift, ranked as A4; A7 if training prefers it"), cell("extra")],
  ];
  table(s, data, { x: M, y: 1.4, w: CW, colW: [3.2, CW - 4.6, 1.4], rowH: 0.5 });
}

// B3. Reproduction details
{
  const s = slide("Backup: full reproduction check", null, 0,
    "Full reproduction table from TeleRAG's own GPT-3.5 logs. Overlap columns are NQ, HotpotQA, TriviaQA.", "B3");
  const N = (t, o = {}) => cell(t, { align: "right", ...o });
  const data = [
    [th("Check"), th("Ours", { align: "right" }), th("Paper", { align: "right" })],
    [cell("Table 3 (NQ): HyDE @ 7 GB"), N("87.3"), N("87.3")],
    [cell("Table 3: SubQuestion @ 7 GB"), N("76.4"), N("76.4")],
    [cell("Table 3: Self-RAG @ 1.25 GB"), N("31.0"), N("31.0")],
    [cell("Table 3: Iter-RetGen @ 2.5 GB", { color: RUST, bold: true }), N("50.6", { color: RUST, bold: true }), N("45.1", { color: RUST, bold: true })],
    [cell("Table 1 overlap: HyDE"), N("73.1 / 75.3 / 73.3"), N("73.1 / 75.3 / 73.1")],
    [cell("Table 1 overlap: SubQuestion"), N("63.2 / 62.5 / 61.7"), N("63.2 / 62.5 / 61.6")],
    [cell("Table 1 overlap: Iter-RetGen round 1"), N("83.8 / 89.4 / 86.3"), N("83.8 / 89.4 / 86.1")],
  ];
  table(s, data, { x: M, y: 1.4, w: CW, colW: [5.0, (CW - 5) / 2, (CW - 5) / 2], rowH: 0.52 });
  text(s, "All values in %. From TeleRAG's own logs with its repo conventions.", { x: M, y: 5.7, w: CW, h: 0.3, fontSize: 12, color: MUTED });
}

// the spoken script as a document, plus the Q&A and glossary in SPEAKER_QA.md
function writeScript() {
  const first = PRESENTERS.map((p) => p.split(" ")[0]);
  const byWho = PRESENTERS.map((_, i) => SCRIPT.filter((x) => x.who === i));
  const secs = (xs) => xs.reduce((a, x) => a + x.seconds, 0);
  const out = [
    "# Speaker script: Smarter Prediction for Lookahead Retrieval",
    "",
    "Group 13, COSC 5606, Friday December 4, 2026, 9:36 AM. 10 minutes for talk and demo, then 2 minutes of questions.",
    "Generated by presentation/build_deck.js from the slide notes, so it always matches the deck.",
    "",
    "## Who presents what",
    "",
    "| Speaker | Slides | Time |",
    "|---|---|---|",
    ...byWho.map((xs, i) => `| ${PRESENTERS[i]} | ${xs.map((x) => x.label).join(", ")} | about ${Math.round(secs(xs) / 6) / 10} min${i === 2 ? " plus the 90 second demo" : ""} |`),
    "",
    "Hand over by name: Victor ends slide 5 with \"Ifeanyi will now show how we tested it\", and Ifeanyi ends slide 10 with \"Benjamin will explain what drives this and show the demo\".",
    "Speak to the room, not the slide. The slide shows the facts; the script below is what you say. Read it twice out loud tonight.",
    "",
  ];
  for (const x of SCRIPT) {
    const who = x.who === null ? "backup, anyone" : first[x.who];
    out.push(`## Slide ${x.label}: ${x.title}`, "", `**${who}**${x.seconds ? `, about ${x.seconds} seconds` : ""}`, "", x.script, "");
  }
  const qa = path.join(__dirname, "SPEAKER_QA.md");
  if (fs.existsSync(qa)) out.push(fs.readFileSync(qa, "utf8").trim(), "");
  const md = out.join("\n");
  if (/[\u2013\u2014]/.test(md)) throw new Error("long dash in the speaker script");
  fs.writeFileSync(path.join(__dirname, "SPEAKER_SCRIPT.md"), md);
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  // pptxgenjs's default master uses an en dash as the level 2 and 4 bullet; the deck must contain none
  const JSZip = require("jszip");
  const zip = await JSZip.loadAsync(fs.readFileSync(OUT));
  const master = "ppt/slideMasters/slideMaster1.xml";
  zip.file(master, (await zip.file(master).async("string")).replace(/char="–"/g, 'char="-"'), { createFolders: false });
  fs.writeFileSync(OUT, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  for (const name of Object.keys(zip.files)) {
    if (/[–—]/.test(await zip.file(name)?.async("string") ?? "")) throw new Error(`long dash left in ${name}`);
  }
  writeScript();
  console.log(`wrote ${OUT}; ${page} main slides, notes total ${totalSeconds} s (${(totalSeconds / 60).toFixed(1)} min) excluding the demo`);
})();
