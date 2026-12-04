// Builds presentation/Smarter_Prediction_Lookahead_Retrieval.pptx.
// From the project root:
//   (cd presentation && npm install)          # once
//   python3 presentation/crop_figures.py      # HyDE panel of fig1
//   node presentation/build_deck.js
// Result numbers are read from results/summary.csv and asserted against REPORT.md.
// Visual tokens come from the design system's colors_and_type.css (paper, ink, rust, stone).
// Inter and JetBrains Mono do not ship with Office, so Arial and Consolas stand in.

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const OUT = path.join(__dirname, "Smarter_Prediction_Lookahead_Retrieval.pptx");
const FIG1 = path.join(__dirname, "assets", "fig1_hyde.png");
const TELERAG_FIG = path.join(__dirname, "assets", "telerag_design.png");
const DEMO_REPLAY = path.join(ROOT, "results", "demo", "demo_replay.txt");
// Title slide and speaker notes; edit here. Speaker 1 has slides 1 to 5, Speaker 2 slides 6 to 9, Speaker 3 the demo to the end.
const PRESENTERS = ["Victor Obichukwuka Anayo", "Ifeanyi Igweze", "Benjamin Ufedo Adegbe"];
const COURSE = "COSC 5606 Database Management Systems", SCHOOL = "Algoma University", INSTRUCTOR = "Md Al Maruf";
const DATE = "Friday, December 4, 2026", GROUP = "Group 13";
const CODE_URL = "https://github.com/christopher-igweze/telerag-lookahead";

// --- tokens (colors_and_type.css) ---
const PAPER = "EAE7E0", PAPER_LIGHT = "F7F5EF", INK = "1A1A1A", RUST = "B8532A", STONE = "8A8680";
const RUST_BRIGHT = "CF6939", STONE_WARM = "8A857C";
const SANS = "Arial", MONO = "Consolas";
const THEME = {
  name: "Paper Ink Rust",
  headFontFace: SANS,
  bodyFontFace: SANS,
  colors: {
    dk1: INK, lt1: PAPER, dk2: "1F1D1A", lt2: PAPER_LIGHT,
    accent1: RUST, accent2: STONE, accent3: INK, accent4: RUST_BRIGHT, accent5: STONE_WARM, accent6: PAPER_LIGHT,
    hlink: RUST, folHlink: STONE,
  },
};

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
// REPORT.md Summary / Results / RQ3 values the slides quote.
const expect = [
  [f1(HIT("hyde", "A1")), "28.5"], [f1(HIT("hyde", "Best")), "45.9"], [f1(HIT("hyde", "A2a")), "53.2"],
  [f1(pct("hyde", "1.25", "Best", "byte_cov")), "26.7"], [f1(pct("hyde", "1.25", "A1", "byte_cov")), "28.5"],
  [f0(GAP("hyde", "Best")), "71"], [f0(GAP("subq", "Best")), "65"], [f0(GAP("iter", "Best")), "80"],
  [f0(GAP("selfrag", "Best")), "100"], [f0(GAP("hyde", "A4")), "47"], [f0(GAP("iter", "A4")), "77"],
];
for (const [got, want] of expect) if (got !== want) throw new Error(`summary.csv gives ${got}, REPORT.md says ${want}`);

// --- deck ---
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Smarter Prediction for Lookahead Retrieval";
pres.author = PRESENTERS.join(", ");
pres.theme = { headFontFace: SANS, bodyFontFace: SANS };

const W = 13.333, M = 0.6, CW = W - 2 * M;
const FOOTER = "Smarter Prediction for Lookahead Retrieval   |   Group 13";

pres.defineSlideMaster({
  title: "Title",
  background: { color: PAPER },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 1.6, w: CW, h: 1.9, fontFace: SANS,
      fontSize: 54, bold: true, color: INK, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "Content",
  background: { color: PAPER },
  margin: [0.5, M, 0.6, M],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.4, w: CW, h: 0.9, fontFace: SANS,
      fontSize: 34, bold: true, color: INK, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: FOOTER, options: { x: M, y: 6.95, w: 8, h: 0.3, fontFace: MONO, fontSize: 11, color: STONE, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 6.95, w: 0.6, h: 0.3, fontFace: MONO, fontSize: 11, color: STONE, align: "right", margin: 0 },
});
// ink slab: one technical callout surface, for the demo
pres.defineSlideMaster({
  title: "Slab",
  background: { color: INK },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.9, w: CW, h: 1.0, fontFace: SANS,
      fontSize: 44, bold: true, color: PAPER, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: FOOTER, options: { x: M, y: 6.95, w: 8, h: 0.3, fontFace: MONO, fontSize: 11, color: STONE_WARM, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 6.95, w: 0.6, h: 0.3, fontFace: MONO, fontSize: 11, color: STONE_WARM, align: "right", margin: 0 },
});

let totalSeconds = 0, speaker = 1;
function slide(master, section, title, seconds, notes) {
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  if (title !== null) s.addText(title, { placeholder: "title" });
  if (seconds) totalSeconds += seconds;
  s.addNotes(`Speaker ${speaker} (${PRESENTERS[speaker - 1]}). ` +
    `${seconds ? `Target: ${seconds} seconds.` : "Not counted in the 8 minutes of slides."}\n\n${notes}`);
  return s;
}
// every text box: no padding so text aligns with shapes, body font by default
function text(s, t, o) {
  s.addText(t, { isTextBox: true, margin: 0, fontFace: SANS, color: INK, fontSize: 20, valign: "top", ...o });
}
function frame(s, x, y, w, h, line = INK, dash) {
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { type: "none" }, line: { color: line, width: 1, dashType: dash } });
}
function rule(s, y, x = M, w = CW, color = INK) {
  s.addShape(pres.shapes.LINE, { x, y, w, h: 0, line: { color, width: 0.75 } });
}
// a negative extent corrupts the file, so an upward arrow is drawn flipped
function arrow(s, x, y, w, h) {
  s.addShape(pres.shapes.LINE, { x, y: Math.min(y, y + h), w, h: Math.abs(h), flipV: h < 0,
    line: { color: INK, width: 1.25, endArrowType: "triangle" } });
}
const cell = (t, o = {}) => ({ text: t, options: o });

// 1. Title
pres.addSection({ title: "Introduction" });
{
  const s = slide("Title", "Introduction", null, 20,
    `Hi, we're ${GROUP}: ${PRESENTERS.join(", ")}. Our research project is on TeleRAG, a 2025 paper about making ` +
    "retrieval-augmented generation faster by prefetching parts of the vector index onto the GPU. " +
    "We asked one question: can a smarter prediction of what to prefetch get much closer to the best possible result? " +
    "We'll show the setup, the results, a short live demo, and the limits of what we did.");
  text(s, `${COURSE}   |   ${SCHOOL}`.toUpperCase(), { x: M, y: 0.9, w: CW, h: 0.4, fontFace: MONO, fontSize: 14, color: STONE, charSpacing: 2 });
  s.addText([
    { text: "Smarter Prediction for", options: { breakLine: true } },
    { text: "Lookahead Retrieval", options: { color: RUST } },
  ], { placeholder: "title" });
  text(s, "A simulation study of TeleRAG's lookahead prefetching", { x: M, y: 3.5, w: CW, h: 0.5, fontSize: 24 });
  text(s, "Paper studied: TeleRAG, arXiv 2502.20969", { x: M, y: 4.05, w: CW, h: 0.3, fontFace: MONO, fontSize: 14, color: STONE });
  text(s, PRESENTERS.join("   |   "), { x: M, y: 4.6, w: CW, h: 0.45, fontSize: 22, bold: true });
  text(s, `Course final project (research project)   |   Instructor: ${INSTRUCTOR}`, { x: M, y: 5.25, w: CW, h: 0.4, fontFace: MONO, fontSize: 16, color: STONE });
  text(s, `${GROUP}   |   ${DATE}`, { x: M, y: 5.7, w: CW, h: 0.4, fontFace: MONO, fontSize: 16, color: STONE });
}

// 2. Problem: TeleRAG's own design figure (Apache 2.0, ext/TeleRAG/assets/design.svg rendered at 3x)
{
  const s = slide("Content", "Introduction", "TeleRAG prefetches while the LLM is still rewriting", 50,
    "This is TeleRAG's own design figure. Many RAG pipelines first ask the LLM to rewrite the question: HyDE writes a fake " +
    "answer passage, SubQuestion splits it, Iter-RetGen adds the previous answer. The index is 60 GiB in 4,096 clusters, and the GPU " +
    "has room for a slice. Step 2: while the LLM writes, TeleRAG predicts which clusters the final query will need, ranking them by " +
    "the original question, and prefetches them to the GPU. Step 3: when the rewritten query is ready, clusters already on the GPU " +
    "are searched there; missed ones are searched on the slower CPU. So the whole game is the prediction in step 2.");
  const iw = CW, ih = iw * 1005 / 2631;
  s.addImage({ path: TELERAG_FIG, x: M, y: 1.45, w: iw, h: ih,
    altText: "TeleRAG design: query, identify and predict clusters, prefetch them to the GPU during pre-retrieval generation, then search on GPU and CPU" });
  text(s, "Figure from TeleRAG (Lin et al., arXiv 2502.20969), github.com/uw-syfi/TeleRAG, Apache 2.0.",
    { x: M, y: 1.45 + ih + 0.08, w: CW, h: 0.3, fontFace: MONO, fontSize: 12, color: STONE });
  text(s, [{ text: "Our study changes one box: ", options: { bold: true, color: RUST } },
    { text: "the prediction in step 2, labelled Identify & Predict." }],
  { x: M, y: 6.35, w: CW, h: 0.4, fontSize: 20 });
}

// 3. Related work: other prefetching and caching methods (sources in paper/refs.bib)
{
  const s = slide("Content", "Introduction", "Other prefetching and caching methods", 35,
    "TeleRAG is not the only system that moves data closer before it is needed. Belady's optimal cache evicts what is needed furthest " +
    "in the future; it needs the future, which is exactly what our oracles are. Database buffer pools like LRU-K keep pages that were " +
    "used recently, but only react after a first use. Learned prefetchers predict the next memory addresses from long histories. " +
    "Rummy streams the same IVF clusters to the GPU, but only once the real query is known. RAGCache and PipeRAG speed up RAG by " +
    "caching the LLM's document states or running retrieval alongside generation. RaLMSpec guesses search results and must roll back " +
    "wrong guesses. TeleRAG guesses which clusters to move, and a wrong guess only costs a slower CPU search. Nobody measured how good that guess can get.");
  const H = { bold: true, fontSize: 16, color: STONE, fontFace: MONO };
  const R = (w, v) => [cell(w, { fontFace: MONO, bold: true, fontSize: 16 }), cell(v, { fontSize: 16 })];
  const data = [
    [cell("Work", H), cell("What it caches or prefetches, and how TeleRAG differs", H)],
    R("Belady 1966, optimal cache", "Evicts what is needed furthest in the future. Needs the future: our oracles play this role."),
    R("LRU-K, SIGMOD 1993", "Database buffer pool keeps recently reused pages. Reacts after a use; TeleRAG fetches before first use."),
    R("Hashemi et al., ICML 2018", "Learns past memory access patterns to prefetch. TeleRAG predicts from the question's meaning."),
    R("Rummy, NSDI 2024", "Streams IVF clusters to the GPU behind other queries' search, once the real query is known."),
    R("RAGCache 2026, PipeRAG 2025", "Cache document KV states, or overlap retrieval with generation: speed up steps around search."),
    R("RaLMSpec, ICML 2024", "Guesses search results from a local cache, then verifies and rolls back. TeleRAG's misses fall back to CPU."),
  ];
  s.addTable(data, { x: M, y: 1.5, w: CW, colW: [3.6, CW - 3.6], rowH: 0.56, fontFace: SANS, fontSize: 16, color: INK,
    valign: "middle", margin: [0, 0.12, 0, 0.12], border: { type: "solid", pt: 0.5, color: STONE } });
  text(s, [{ text: "The gap: ", options: { bold: true, color: RUST } },
    { text: "TeleRAG prefetches by guessing. Nobody measured how good the guess can get." }],
  { x: M, y: 5.75, w: CW, h: 0.45, fontSize: 20 });
  text(s, "Full references: paper/refs.bib in our repo.", { x: M, y: 6.35, w: CW, h: 0.3, fontFace: MONO, fontSize: 12, color: STONE });
}

// 4. Headroom
{
  const a1 = HIT("hyde", "A1"), orc = HIT("hyde", "A2a");
  const s = slide("Content", "Introduction", "Small budgets leave a large gap to the oracle", 50,
    `On HyDE, at the smallest budget TeleRAG uses, 1.25 GiB, TeleRAG's ranking hits ${f1(a1)} percent of the clusters ` +
    `the final query needs. An oracle that already knows the final query, with the same budget, reaches ${f1(orc)} percent. ` +
    "The other pipelines show gaps of 18 to 25 points too. Hit rate here means the share of q-out's top 256 clusters that " +
    "were already on the GPU. So our research question is: how much of that gap can a smarter predictor close, using only " +
    "information that is really available before the rewrite is finished?");
  const bx = 4.1, bw = 7.6, bh = 0.7;
  const bars = [["TeleRAG (A1)", a1, INK, 1.8], ["Oracle, knows q-out (A2a)", orc, STONE, 2.8]];
  for (const [label, v, color, y] of bars) {
    text(s, label, { x: M, y, w: bx - M - 0.2, h: bh, valign: "middle", fontSize: 20 });
    s.addShape(pres.shapes.RECTANGLE, { x: bx, y, w: bw * v / 100, h: bh, fill: { color }, line: { color, width: 0 } });
    text(s, `${f1(v)}%`, { x: bx + bw * v / 100 + 0.2, y, w: 2, h: bh, valign: "middle", fontSize: 32, bold: true });
  }
  frame(s, bx, 1.8, bw, 1.7, STONE, "dash");
  text(s, "100%", { x: bx + bw - 0.8, y: 3.55, w: 0.8, h: 0.3, fontFace: MONO, fontSize: 12, color: STONE, align: "right" });
  text(s, `HyDE, cluster hit rate, nprobe 256, mean of 3 datasets x 3 splits. Gap: ${f1(orc - a1)} points; 18 to 25 points on the other pipelines.`,
    { x: M, y: 4.0, w: CW, h: 0.35, fontFace: MONO, fontSize: 14, color: STONE });
  rule(s, 4.75);
  text(s, [{ text: "Research question: ", options: { color: RUST, bold: true } },
    { text: "how much of this gap can smarter prediction close, using only what is known before q-out is finished?", options: { bold: true } }],
  { x: M, y: 5.0, w: CW, h: 1.2, fontSize: 26 });
}

// 5. Setup: our own pipeline diagram, same four stages as TeleRAG, prediction swapped, GPU simulated
pres.addSection({ title: "Method" });
{
  const s = slide("Content", "Method", "Our study: the same pipeline, simulated", 45,
    "This is our version of TeleRAG's pipeline, with the same four stages. The query is one of TeleRAG's own 1,024 questions per dataset " +
    "from NQ, HotpotQA and TriviaQA. The rewrite comes from Llama 3.2 3B running locally, logged token by token, 12,288 generations, " +
    "so we can replay what was known at every point of the stream. Prediction is the only box we change: TeleRAG's A1 against our " +
    "predictors A3 to Best. The GPU copy is simulated on TeleRAG's own 60 GiB index: we compute which clusters fit the budget. " +
    "Search scores the hit rate against q-out's top 256 clusters and compares it with an oracle that knows q-out. " +
    "We did not time real transfers. The whole run took 10 hours 41 minutes on an Apple M4.");
  const SL = (t) => ({ text: t, options: { fontFace: MONO, bold: true, fontSize: 14, color: STONE, charSpacing: 1, breakLine: true } });
  const D = (t, o = {}) => ({ text: t, options: { fontSize: 15, ...o } });
  const T = (t) => ({ text: t, options: { bold: true, fontSize: 19, breakLine: true } });
  const yT = 1.6, hT = 0.95, yB = 3.15, hB = 1.45, gap = 0.4;
  const xQ = M, wQ = 2.2, xP = xQ + wQ + gap, wP = 2.95, xG = xP + wP + gap, wG = 2.95, xS = xG + wG + gap, wS = W - M - xS;
  const box = (x, y, w, h, runs, line) => { frame(s, x, y, w, h, line); text(s, runs, { x: x + 0.15, y, w: w - 0.3, h, valign: "middle" }); };
  box(xQ, yT, wQ, yB + hB - yT, [SL("QUERY"), T("q-in"), D("3,072 questions: NQ, HotpotQA, TriviaQA")]);
  box(xP, yT, W - M - xP, hT, [SL("LLM REWRITE"), T("Llama 3.2 3B rewrites q-in into q-out"),
    D("HyDE, SubQuestion, Iter-RetGen, Self-RAG; every token logged (12,288 generations)")]);
  box(xP, yB, wP, hB, [SL("PREDICTION"), T("A1 (TeleRAG) or A3 to Best"), D("ranks the 4,096 clusters")], RUST);
  box(xG, yB, wG, hB, [SL("GPU COPY (SIMULATED)"), T("fill budget B"), D("1.25 to 10 GiB of TeleRAG's 60 GiB IVF index")]);
  box(xS, yB, wS, hB, [SL("SEARCH"), T("q-out's top 256"), D("hit if already cached; compared with an oracle")]);
  text(s, "WHAT WE CHANGE", { x: xP, y: yB + hB + 0.08, w: wP, h: 0.3, fontFace: MONO, fontSize: 13, bold: true, color: RUST });
  arrow(s, xQ + wQ, yT + hT / 2, gap, 0); arrow(s, xQ + wQ, yB + hB / 2, gap, 0);
  arrow(s, xP + wP, yB + hB / 2, gap, 0); arrow(s, xG + wG, yB + hB / 2, gap, 0);
  arrow(s, xP + 0.5, yT + hT, 0, yB - yT - hT); arrow(s, xS + 0.5, yT + hT, 0, yB - yT - hT);
  const lbl = { fontFace: MONO, fontSize: 12, color: STONE, valign: "middle" };
  text(s, "partial rewrite every 4 tokens", { x: xP + 0.65, y: yT + hT, w: 3.6, h: yB - yT - hT, ...lbl });
  text(s, "finished q-out", { x: xS + 0.65, y: yT + hT, w: 2.2, h: yB - yT - hT, ...lbl });
  rule(s, 5.25);
  text(s, [{ text: "Simulation only: ", options: { bold: true, color: RUST } },
    { text: "hits come from which clusters are cached when q-out is ready. No GPU transfer or search is timed." }],
  { x: M, y: 5.45, w: CW, h: 0.75 });
  text(s, "TeleRAG's index: 21M passages, IVF4096, Contriever. 5 budgets x 3 train/test splits. Apple M4, 16 GiB: 10 h 41 min.",
    { x: M, y: 6.3, w: CW, h: 0.35, fontFace: MONO, fontSize: 13, color: STONE });
}

// 6. Predictors
speaker = 2;
{
  const s = slide("Content", "Method", "What each predictor uses to pick clusters", 55,
    "All predictors fill the same byte budget; they differ in how they rank clusters. A1 is TeleRAG itself. " +
    "A2a and A2b are oracles: they see the finished query, so they are upper bounds, not something you can deploy. " +
    "A3 re-ranks every 4 tokens using the partial rewrite. A4 is size-aware: it learns how likely each rank position is " +
    "to be hit and divides by cluster size, so small likely clusters go first. A5 adds popularity, A6 learns how queries " +
    "drift from the question, A7 gives longer rewrites a bigger budget. Best combines A3, A6 and A4, and uses A7 if training prefers it. " +
    "Anything learned is fit on the train half and scored on the test half. " +
    "Our proposal feedback asked for a smaller core experiment with the rest as extras. The core is the headroom, A1 against the oracles, " +
    "plus streaming and size awareness. Popularity, drift, per-question budgets and their combination are the extras. " +
    "Because the simulation runs on a laptop, we ran the core and every extra.");
  const H = { bold: true, fontSize: 18, color: STONE, fontFace: MONO };
  const C = (t) => cell(t, { fontFace: MONO, fontSize: 16, bold: t === "core", color: t === "core" ? RUST : STONE });
  const P = (t, o = {}) => cell(t, { fontFace: MONO, bold: true, ...o });
  const data = [
    [cell("Predictor", H), cell("Ranks clusters by", H), cell("Scope", H)],
    [P("A1  TeleRAG"), cell("q-in's nearest clusters, nearest first"), C("baseline")],
    [P("A2a, A2b  oracles"), cell("the finished q-out: most clusters / most bytes"), C("bound")],
    [P("A3  streaming"), cell("re-ranking every 4 tokens from the partial rewrite"), C("core")],
    [P("A4  size-aware"), cell("learned hit chance per byte: small likely clusters first"), C("core")],
    [P("A5  popularity"), cell("A1 plus how often a cluster was a target in training"), C("extra")],
    [P("A6  drift"), cell("a predicted q-out: q-in plus a learned drift (ridge)"), C("extra")],
    [P("A7  per-question"), cell("A1, budget scaled by predicted rewrite length"), C("extra")],
    [P("Best", { color: RUST }), cell("A3's schedule on A6's drift, ranked as A4; A7 if it helps", { color: RUST }), C("extra")],
  ];
  s.addTable(data, { x: M, y: 1.55, w: CW, colW: [3.2, CW - 4.6, 1.4], rowH: 0.5, fontFace: SANS, fontSize: 18, color: INK,
    valign: "middle", margin: [0, 0.12, 0, 0.12], border: { type: "solid", pt: 0.5, color: STONE } });
  text(s, [{ text: "Core experiment: ", options: { bold: true, color: RUST } },
    { text: "headroom, A3, A4. Extras: A5 to A7 and Best. We ran all of it." }],
  { x: M, y: 6.15, w: CW, h: 0.4, fontSize: 20 });
  text(s, "A4 to A7 and Best are fit on the train half of each split and scored on the test half.",
    { x: M, y: 6.6, w: CW, h: 0.3, fontFace: MONO, fontSize: 12, color: STONE });
}

// 7. Reproduction check
{
  const s = slide("Content", "Method", "Check: the code reproduces TeleRAG's tables", 35,
    "Before trusting any new number, we checked that our simulator reproduces the paper from TeleRAG's own GPT-3.5 logs. " +
    "Table 3 hit rates for HyDE, SubQuestion and Self-RAG match exactly, and the Table 1 overlaps match to within 0.2 points. " +
    "The one miss is Iter-RetGen in Table 3: 50.6 against 45.1. The paper gives no formula for multi-round hit rate; the repo's rule " +
    "gives 50.6, and the same log reproduces its Table 1 row, so the data is right. " +
    "We also checked our Llama rewrites: they drift about as far from the question as GPT-3.5's did, HyDE overlap 70.5 to 72.5 against 73.1 to 75.3.");
  const H = { bold: true, fontSize: 20, color: STONE, fontFace: MONO };
  const N = (t, o = {}) => cell(t, { fontFace: MONO, align: "right", ...o });
  const miss = { color: RUST, bold: true };
  const data = [
    [cell("Check", H), cell("Ours", { ...H, align: "right" }), cell("Paper", { ...H, align: "right" })],
    [cell("Table 3 (NQ): HyDE @ 7 GB"), N("87.3"), N("87.3")],
    [cell("Table 3: SubQuestion @ 7 GB"), N("76.4"), N("76.4")],
    [cell("Table 3: Self-RAG @ 1.25 GB"), N("31.0"), N("31.0")],
    [cell("Table 3: Iter-RetGen @ 2.5 GB", miss), N("50.6", miss), N("45.1", miss)],
    [cell("Table 1 overlap: HyDE"), N("73.1 / 75.3 / 73.3"), N("73.1 / 75.3 / 73.1")],
    [cell("Table 1 overlap: SubQuestion"), N("63.2 / 62.5 / 61.7"), N("63.2 / 62.5 / 61.6")],
    [cell("Table 1 overlap: Iter-RetGen round 1"), N("83.8 / 89.4 / 86.3"), N("83.8 / 89.4 / 86.1")],
  ];
  s.addTable(data, { x: M, y: 1.55, w: CW, colW: [5.1, 3.5, 3.5], rowH: 0.5, fontFace: SANS, fontSize: 20, color: INK,
    valign: "middle", margin: [0, 0.12, 0, 0.12], border: { type: "solid", pt: 0.5, color: STONE } });
  text(s, "From TeleRAG's own logs, repo conventions. Overlap columns: NQ / HotpotQA / TriviaQA. All values in %.", { x: M, y: 5.65, w: CW, h: 0.3, fontFace: MONO, fontSize: 14, color: STONE });
  text(s, "6 of 7 match within 0.2 points. Llama's rewrites drift about as far as GPT-3.5's.",
    { x: M, y: 6.1, w: CW, h: 0.45, fontSize: 20 });
}

// 8. Main result
pres.addSection({ title: "Results" });
{
  const s = slide("Content", "Results", "Best closes 65 to 80% of the gap at 1.25 GiB", 60,
    "This is the main result, shown for HyDE. Blue is TeleRAG, green dashed is the oracle, orange is Best. " +
    `At 1.25 GiB Best goes from ${f1(HIT("hyde", "A1"))} to ${f1(HIT("hyde", "Best"))} percent, against an oracle at ${f1(HIT("hyde", "A2a"))}. ` +
    `Measured as a share of the gap between TeleRAG and the oracle, Best closes ${f0(GAP("hyde", "Best"))} percent on HyDE, ` +
    `${f0(GAP("subq", "Best"))} on SubQuestion, ${f0(GAP("iter", "Best"))} on Iter-RetGen, and all of it on Self-RAG. ` +
    "It holds on every dataset, and the 95 percent intervals over the three splits are at most plus or minus 2.5 points. " +
    "At 7 and 10 GiB Best brings HyDE to 98 to 99.5 percent.");
  const iw = 6.7, ih = iw * 497 / 720;
  s.addImage({ path: FIG1, x: M, y: 1.5, w: iw, h: ih, altText: "HyDE cluster hit rate vs prefetch budget: A1 TeleRAG, Best, A2a count oracle, A2b byte oracle" });
  text(s, "Figure 1, HyDE panel. Mean of 3 datasets x 3 splits, nprobe 256.", { x: M, y: 1.5 + ih + 0.1, w: iw, h: 0.3, fontFace: MONO, fontSize: 12, color: STONE });
  const rx = 7.8, rw = W - M - rx;
  text(s, "65 to 80%", { x: rx, y: 1.6, w: rw, h: 0.95, fontSize: 54, bold: true, color: RUST });
  text(s, "of the TeleRAG-to-oracle gap on HyDE, SubQuestion and Iter-RetGen (100% on Self-RAG)", { x: rx, y: 2.6, w: rw, h: 1.0, fontSize: 18 });
  rule(s, 3.85, rx, rw);
  const kv = [["TeleRAG", HIT("hyde", "A1")], ["Best", HIT("hyde", "Best")], ["Oracle", HIT("hyde", "A2a")]];
  kv.forEach(([k, v], i) => {
    text(s, k, { x: rx, y: 4.0 + i * 0.55, w: 2.5, h: 0.5, fontSize: 24, valign: "middle", bold: k === "Best" });
    text(s, `${f1(v)}%`, { x: rx + 2.5, y: 4.0 + i * 0.55, w: rw - 2.5, h: 0.5, fontSize: 24, valign: "middle", align: "right", fontFace: MONO, bold: k === "Best" });
  });
  text(s, "HyDE hit rate at 1.25 GiB", { x: rx, y: 5.7, w: rw, h: 0.3, fontFace: MONO, fontSize: 14, color: STONE });
  text(s, "Holds on every dataset; 95% intervals within plus or minus 2.5 points.", { x: rx, y: 6.05, w: rw, h: 0.65, fontSize: 16 });
}

// 9. What drives it
{
  const s = slide("Content", "Results", "Size awareness and streaming do the work", 60,
    "Which ingredient matters? This table is the share of the gap each predictor closes on its own at 1.25 GiB. " +
    "Size awareness, A4, is the biggest single gain: 47 to 77 percent. Streaming, A3, helps when the rewrite is long: " +
    "on HyDE, re-predicting every 4 tokens adds 9.3 points, every 16 tokens only 3.4. On Iter-RetGen, Llama's answers are " +
    "3 to 4 tokens long, so there is almost nothing to stream. Popularity, drift and per-question budgets add little or nothing. " +
    "One honest catch: A4 wins by caching more, smaller clusters. The share of q-out's bytes that is cached does not improve; " +
    "Best covers 26.7 percent of the bytes on HyDE against 28.5 for TeleRAG. If search time is driven by bytes scanned rather than " +
    "clusters, that gain disappears.");
  const H = { bold: true, fontSize: 16, color: STONE, fontFace: MONO, align: "right" };
  const pipes = ["hyde", "subq", "iter"];
  const data = [[cell("Predictor", { ...H, align: "left" }), cell("HyDE", H), cell("SubQ", H), cell("Iter", H)]];
  for (const p of ["A3", "A4", "A5", "A6", "A7", "Best"]) {
    const o = p === "Best" ? { bold: true } : {};
    data.push([cell(p, { fontFace: MONO, bold: true }), ...pipes.map((q) => cell(f0(GAP(q, p)), { fontFace: MONO, align: "right", ...o }))]);
  }
  s.addTable(data, { x: M, y: 1.55, w: 5.6, colW: [1.7, 1.3, 1.3, 1.3], rowH: 0.52, fontFace: SANS, fontSize: 20, color: INK,
    valign: "middle", margin: [0, 0.12, 0, 0.12], border: { type: "solid", pt: 0.5, color: STONE } });
  text(s, "% of the oracle gap closed at 1.25 GiB, nprobe 256, mean of 3 datasets x 3 splits.",
    { x: M, y: 5.35, w: 5.6, h: 0.6, fontFace: MONO, fontSize: 13, color: STONE });
  const rx = 6.8, rw = W - M - rx;
  text(s, [{ text: "A4, size-aware: ", options: { bold: true } }, { text: "the biggest single gain at small budgets." }],
    { x: rx, y: 1.55, w: rw, h: 0.7, fontSize: 20 });
  text(s, [{ text: "A3, streaming: ", options: { bold: true } }, { text: "helps when the rewrite is long. HyDE: every 4 tokens adds 9.3 points, every 16 only 3.4." }],
    { x: rx, y: 2.4, w: rw, h: 1.0, fontSize: 20 });
  text(s, [{ text: "A5, A6, A7: ", options: { bold: true } }, { text: "little or nothing." }],
    { x: rx, y: 3.55, w: rw, h: 0.4, fontSize: 20 });
  rule(s, 4.25, rx, rw);
  text(s, [{ text: "The catch: ", options: { bold: true, color: RUST } },
    { text: `A4 caches more, smaller clusters. Byte coverage does not improve: Best ${f1(pct("hyde", "1.25", "Best", "byte_cov"))}% vs TeleRAG ${f1(pct("hyde", "1.25", "A1", "byte_cov"))}% (HyDE, 1.25 GiB).` }],
  { x: rx, y: 4.45, w: rw, h: 1.5, fontSize: 20 });
}

// 10. Live demo
speaker = 3;
pres.addSection({ title: "Demo" });
{
  const s = slide("Slab", "Demo", "One question, streamed", 0,
    "About 90 seconds, run live in a terminal. Not counted in the slide time.\n\n" +
    "Run: .venv/bin/python src/demo.py (plain replay, needs no network). " +
    "If Ollama is already running and warmed, add --live for a fresh rewrite; the numbers come out identical because generation is deterministic. " +
    "Make the terminal at least 100 columns wide at projector font size, and run the command directly, not through a pipe.\n\n" +
    "Say: this replays one saved Llama rewrite token by token. Watch the rewrite appear, and watch Best's prefetch picks change " +
    "as tokens arrive. At the end, the table shows each predictor's hit rate on this question against the oracle at 1.25 GiB. " +
    "If the terminal fails, go to the next slide, which shows the same final table, and talk through it.");
  text(s, "LIVE DEMO", { x: M, y: 0.5, w: 4, h: 0.35, fontFace: MONO, fontSize: 14, color: RUST_BRIGHT, charSpacing: 2 });
  const lw = 8.0;
  frame(s, M, 2.3, lw, 0.9, PAPER);
  text(s, "python src/demo.py", { x: M + 0.25, y: 2.3, w: lw - 0.5, h: 0.9, fontFace: MONO, fontSize: 30, color: PAPER, valign: "middle" });
  text(s, "What to watch", { x: M, y: 3.6, w: lw, h: 0.4, fontSize: 20, bold: true, color: PAPER });
  text(s, [
    { text: "The rewrite streams in, token by token.", options: { bullet: true, breakLine: true } },
    { text: "Best's prefetch picks change as tokens arrive.", options: { bullet: true, breakLine: true } },
    { text: "Final table: each predictor vs the oracle at 1.25 GiB.", options: { bullet: true } },
  ], { x: M, y: 4.1, w: lw, h: 2.2, fontSize: 20, color: PAPER, paraSpaceAfter: 10 });
}

// 11. Backup: demo replay excerpt, only once the demo has written one
if (fs.existsSync(DEMO_REPLAY)) {
  const lines = fs.readFileSync(DEMO_REPLAY, "utf8").trimEnd().split("\n");
  const q = lines.findIndex((l) => l.startsWith("Question"));
  const t = lines.findIndex((l) => /^Predictor\s+Clusters\s+GiB used\s+Hit rate/.test(l));
  if (q < 0 || t < 0) throw new Error("demo_replay.txt: no Question line or final table; update the excerpt rule");
  // the question (and its quoted text on the next line), then the final table to the end
  const excerpt = [...lines.slice(q, q + 2), "", ...lines.slice(t)].join("\n");
  const s = slide("Content", "Demo", "Backup: demo output", 0,
    "Backup only. Show this if the live demo cannot run. It is the saved replay in results/demo/demo_replay.txt. " +
    "Say: for this one NQ question, TeleRAG's fixed ranking hits 28.5 percent of the clusters the final query needs. " +
    "Best, re-ranking every 4 tokens with size awareness, ends at 46.1 percent, against 53.5 for the oracle, so it closes 70 percent of the gap here. " +
    "That is close to the study-wide 71 percent on HyDE at 1.25 GiB.");
  text(s, excerpt, { x: M, y: 1.5, w: CW, h: 4.9, fontFace: MONO, fontSize: 18 });
  text(s, "Excerpt from results/demo/demo_replay.txt (python src/demo.py)", { x: M, y: 6.5, w: CW, h: 0.3, fontFace: MONO, fontSize: 12, color: STONE });
}

// 12. Limitations
pres.addSection({ title: "Wrap-up" });
{
  const s = slide("Content", "Wrap-up", "Limitations", 45,
    "Five limits to keep in mind. First, this is a simulation: we never timed transfers or searches, fallback times are estimates. " +
    "Second, hit rate counts clusters, not bytes, and the size-aware gains come from small clusters. Third, we used Llama 3.2 3B " +
    "instead of GPT-3.5, which changes rewrite lengths; that matters most for streaming. Our Iter-RetGen is a new condition, not the paper's. " +
    "Fourth, every choice was tuned at nprobe 256; at 128 Best loses to TeleRAG on Iter-RetGen, so A4 must be learned per nprobe. " +
    "Fifth, encoding a partial rewrite costs 11.8 milliseconds on an idle GPU, but sharing the LLM's GPU slowed generation sharply, " +
    "so a real system should encode on another device. And three splits of one question sample is a small basis for intervals.");
  const items = [
    ["Simulation, not a GPU run", "hits come from which clusters are cached; no transfer or search was timed"],
    ["Clusters, not bytes", "size-aware gains come from more small clusters, not fewer bytes left to search"],
    ["A different LLM", "Llama 3.2 3B, not GPT-3.5: Iter-RetGen is a new condition and rewrite lengths differ"],
    ["Tuned at nprobe 256", "at nprobe 128, Best loses to TeleRAG on Iter-RetGen"],
    ["Encoding cost", "11.8 ms per partial rewrite on an idle GPU; sharing the LLM's GPU slowed generation"],
    ["Small sample", "3 splits of one question sample"],
  ];
  const y0 = 1.55, rh = 0.82;
  items.forEach(([k, v], i) => {
    const y = y0 + i * rh;
    rule(s, y, M, CW, STONE);
    text(s, k, { x: M, y: y + 0.12, w: 3.9, h: rh - 0.2, fontSize: 20, bold: true, valign: "middle" });
    text(s, v, { x: M + 4.1, y: y + 0.12, w: CW - 4.1, h: rh - 0.2, fontSize: 20, valign: "middle" });
  });
  rule(s, y0 + items.length * rh, M, CW, STONE);
}

// 13. Takeaways
{
  const s = slide("Content", "Wrap-up", "Takeaways", 35,
    "Three things to remember. There is real headroom: at 1.25 GiB an oracle nearly doubles TeleRAG's hit rate on HyDE. " +
    "Smarter prediction closes most of it, 65 to 80 percent, mainly from size awareness and from re-predicting as the rewrite streams in. " +
    "But a cluster hit is not a byte saved, so the right predictor depends on what drives search time. Thank you, happy to take questions.");
  const pts = [
    ["1", `There is headroom: at 1.25 GiB an oracle nearly doubles TeleRAG's hit rate on HyDE (${f1(HIT("hyde", "A1"))}% to ${f1(HIT("hyde", "A2a"))}%).`],
    ["2", "Smarter prediction closes most of it: Best closes 65 to 80% of the gap, mainly from size awareness and streaming."],
    ["3", "A cluster hit is not a byte saved: what drives search time decides the right predictor."],
  ];
  pts.forEach(([n, t], i) => {
    const y = 1.6 + i * 1.15;
    text(s, n, { x: M, y, w: 0.7, h: 0.9, fontSize: 44, bold: true, color: RUST });
    text(s, t, { x: M + 0.9, y: y + 0.05, w: CW - 0.9, h: 0.95, fontSize: 22 });
  });
  rule(s, 5.25);
  text(s, "Thank you. Questions?", { x: M, y: 5.4, w: CW, h: 0.7, fontSize: 36, bold: true });
  text(s, [{ text: "Code: ", options: { color: STONE } }, { text: CODE_URL, options: { hyperlink: { url: CODE_URL }, color: INK } }],
    { x: M, y: 6.15, w: CW, h: 0.4, fontFace: MONO, fontSize: 18 });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  try {
    const skill = process.env.PPTX_SKILL_DIR;
    if (!skill) throw new Error("PPTX_SKILL_DIR not set");
    process.env.NODE_PATH = path.join(__dirname, "node_modules"); // lets the skill script find jszip
    require("module").Module._initPaths();
    await require(path.join(skill, "scripts", "apply_theme.js")).applyTheme(OUT, THEME);
  } catch (e) {
    console.warn(`theme colors not applied (${e.message}); slides use explicit hex colors, so they render the same`);
  }
  // pptxgenjs's default master uses an en dash as the level 2 and 4 bullet; the deck must contain none
  const JSZip = require("jszip");
  const zip = await JSZip.loadAsync(fs.readFileSync(OUT));
  const master = "ppt/slideMasters/slideMaster1.xml";
  zip.file(master, (await zip.file(master).async("string")).replace(/char="\u2013"/g, 'char="-"'), { createFolders: false });
  fs.writeFileSync(OUT, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  for (const name of Object.keys(zip.files)) {
    if (/[\u2013\u2014]/.test(await zip.file(name)?.async("string") ?? "")) throw new Error(`long dash left in ${name}`);
  }
  console.log(`wrote ${OUT}; slide notes total ${totalSeconds} s (${(totalSeconds / 60).toFixed(1)} min) excluding the demo`);
})();
