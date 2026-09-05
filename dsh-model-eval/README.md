# dsh-model-eval

A **very simple model-evaluation agent** built on the
[DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness).

It takes one **caption + image** pair and asks DeepSeek's vision model to judge
whether the caption matches the image — labeling it **several times** and capturing
each pass's **reasoning trace**. If the passes disagree, the model's judgment is
treated as **unreliable** and the case is **routed to a human**; if they agree, the
AI label is accepted. Both labels (and whether they agree) are recorded. That
agreement signal is the seed of a real evaluation dataset: it tells you where the
model can be trusted and where human review is still worth its cost.

```
caption + image ──▶ DeepSeek labels it N times (self-consistency)
                         │        each pass: label + reasoning trace
                         ▼
                    passes agree?
                    ├─ no  → unreliable → route to human ──▶ human label
                    └─ yes → reliable   → accept AI label
                                   │
                                   ▼
              record { samples, ai, reliable, human?, agreement }
```

This **self-consistency routing** is a first cut of HERO-style routing — "send a
case to a human when the model's own reasoning is unreliable." It's a simple,
model-agnostic reliability proxy; later steps can replace it with a judge over the
reasoning trace, cost-aware routing under a labeling budget, or your HERO method.
The old flat coin flip is still available as `--strategy coin` for comparison.

## How it uses the harness

This project does **not** fork the harness — it's a "plugin on top" that depends on
the published `@deepseek-ai/dsh-*` packages and boots a minimal
[Cordis](https://github.com/deepseek-ai/deepseek-harness) context with three plugins:

| Plugin | Provides | Role |
|---|---|---|
| `LlmRuntime` (`@deepseek-ai/dsh-llm`) | `ctx.llm` | the streaming model-call API |
| `FileAttachmentStore` (this repo, `src/attachment-store.ts`) | `ctx.attachments` | loads local image files for the vision request |
| `LlmDeepSeek` (`@deepseek-ai/dsh-llm-deepseek`) | `deepseek-official` route | talks to the DeepSeek API |

We never call the DeepSeek HTTP API directly — we ask `ctx.llm.stream(...)` and the
harness handles auth, image upload (Files API), retries, and streaming. See
[`src/deepseek.ts`](src/deepseek.ts).

## The agent workflow (Step 1 → Step 2 → Step 3 in one run)

The overall agent chains all three steps. Start with the Open Images data already tracked in this repository, or upload a dataset `.zip`; the prep agent inspects, reports, and extracts it, the grilling agent interviews you and writes the protocol, then the HERO agent reveals the method and estimates each model's rate with a confidence interval — one continuous session, three harness agent loops.

```
npm run workflow       # opens the first free local port, starting at http://localhost:5179
```

Paste your DeepSeek API key on the landing page to run the real agents; the app keeps it in memory for that local run and does not write `.env`. Mock mode still runs all three agents for free.

If `5179` is already busy, the workflow automatically tries the next port and opens that URL instead.

Produces `<dir>/cleaned/dataset.jsonl`, `<dir>/PROTOCOL.md`, **and** HERO estimates. A **Mock** toggle runs all three agents for free (the files they write and the estimates are real). Each step is also runnable on its own (`npm run prep`, `npm run grill`, `npm run hero:oid`); all share one implementation in [`src/flows.ts`](src/flows.ts).

**Step 3 auto-detects real data.** Point the workflow (or `npm run hero:oid`) at the **OID Rated Image Captions v2** folder and HERO runs on your real captions via [`src/oid-adapter.ts`](src/oid-adapter.ts): estimand µ = each model's true good-caption rate, current round scored cheaply (few raters), calibrated from historical full-rating gold. Any other folder falls back to a synthetic dataset shaped like yours.

## Step 1 — Data preparation agent (discovery)

You have a benchmark dataset but don't really know its structure. Upload it as a **`.zip`** (or point at a folder) and the **data preparation agent** looks inside, **reads the README**, and reports — in plain language — what it contains:

- What files are here (images, annotation files + their columns, docs)?
- Are there **image-text pairs**?
- Are there **silver (machine-generated) labels**?
- Are there **gold (human) labels**?

Then it **asks what you want to extract**, proposes a join **plan**, asks **how many pairs to extract** (a sample size — HERO's current round is a small `n ≪ N`), asks you to approve, and **extracts** the dataset — all in one conversation:

```
npm run prep           # then open http://localhost:5177
```

Full flow (a real harness agent): `inspect_dataset` → `read_doc` → report → `ask_user_decision` (what to extract) → `propose_extraction_plan` → `ask_user_decision` (approve plan) → `extract_dataset`.

It's tuned for datasets like [Open Images](https://storage.googleapis.com/openimages/web/), where the pieces live in **separate files joined by `ImageID`**: `*-machine-imagelabels.csv` (silver), `*-human-imagelabels.csv` (gold), `*_localized_narratives*.jsonl` (image-text), and `*class-descriptions*.csv` (MID → readable name). The extractor **joins them** into one `dataset.jsonl` — image-text pairs with `silverLabel` + `humanLabel` (class MIDs mapped to names).

**When a label needs deriving, the agent asks you — with suggestions.** Some benchmarks store the human judgment as *rating aggregates* (e.g. `COUNT_RATINGS`, `COUNT_GOOD_RATINGS`, `ROUNDED_AVG_USER_RATING`) rather than a single label. The agent detects this and asks how you'd like to turn the ratings into the `humanLabel`, offering explained options — average score, a good/not-good threshold, or the fraction of raters who said "good" — since you may not know the choices up front.

A **Mock** toggle runs the model for free; inspection, the report, and the extraction are always real.

### Single-file extraction (alternative)

If your benchmark is already a single folder + one annotation file (image, caption, model-label, human-label columns), you can also use the lighter extractor directly. Drop it into `benchmark/`, then:

```
npm run clean          # scans ./benchmark → writes ./benchmark/cleaned/
```

It **auto-detects** the dataset's structure — which column is the image, which is the caption, which is an existing label — and normalizes everything into one schema you can understand even before you've explored the raw data:

| field | meaning |
|---|---|
| `id` / `image` | image path, relative to `benchmark/` |
| `text` | the caption paired with the image (the **image-text pair**) |
| `silverLabel` | the **model/LM label** from the benchmark — how the language model rated the text-image match |
| `humanLabel` | the **human label** from the benchmark — the human judgment of the match |
| `source` | the full original annotation row, kept for traceability |

Benchmarks like this already carry **both** labels per pair (a model rating and a human rating of how well the caption describes the image); the cleaner extracts them into `silverLabel` and `humanLabel`. Comparing the two is model evaluation — where the model agreed with humans, and where it didn't.

Outputs land in `benchmark/cleaned/`:
- `dataset.jsonl` — the normalized records (what the eval agent consumes)
- `dataset.csv` — a flat view for a spreadsheet
- `summary.md` — a human-readable report: what was found, columns detected, and warnings (images missing captions, annotation rows with no matching image)

### Two ways to clean

- **Quick (`npm run clean`)** — deterministic one-shot using the *detected* columns and default policy. Reshaping a spreadsheet should be reliable and free, so this path uses no LLM.
- **Interactive agent (`npm run clean-ui`)** — the harness agent loop drives it and **asks you the decisions**: which column is the image, which is the caption, **which is the model (silver) label, which is the human label**, and whether to drop or keep images with no caption. You answer with buttons in the browser; the agent applies your choices and writes the dataset.

```
npm run clean-ui       # then open http://localhost:5176
```

The interactive version is a real harness agent (`analyze_benchmark` → `ask_user_decision` → `write_cleaned_dataset` tools); a **Mock** toggle scripts the model so the whole interaction is free, while the analysis and the file it writes are always real. The AI *vision* labeling comes at the *next* step, filling `silverLabel`.

## Step 2 — Grilling agent (understand the data & protocol)

Once you have a prepared dataset, the **grilling agent** interviews you so you come to *understand your data and the estimation challenge* — before any method is named. The interview style is borrowed from [mattpocock's grill-with-docs](https://claudemarketplaces.com/skills/mattpocock/skills/grill-with-docs): the agent **computes the facts itself**, then asks **one question at a time**, each numbered, with options and a **⭐ recommended answer** — and you can pick **"✓ I've answered enough — wrap up now"** at any point to end.

```
npm run grill          # then open http://localhost:5178
```

The questions build understanding: (1) what model-performance number you want to estimate; (2) whether the plentiful **silver** labels come from *multiple labelers of varying reliability*; (3) the role of the scarce, trusted **gold** labels; (4) whether the bigger worry is *bias* (noisy silver) or *precision* (too little gold); (5) whether items carry **features/covariates**; (6) whether there are **prior evaluation rounds**. It writes **`PROTOCOL.md`** ("Evaluation Notes") capturing this understanding. Deliberately **method-agnostic** — the questions surface exactly the structure a strong estimator will need (multiple noisy silver labelers, a scarce gold reference, covariates, historical rounds), but the method itself (HERO) is introduced later, in Step 3. A **Mock** toggle runs the interview for free; the facts and the written notes are always real.

> The overall agent chains these: **Step 1 prep → Step 2 grilling → (Step 3) evaluation**. Each step is its own harness agent loop.

## Two ways to run it

This project has two implementations of the same eval, so you can compare how much of the harness each uses:

1. **Pipeline** (`npm run eval`, `npm run ui`) — *our* code orchestrates; the harness only makes the model call. Simple and deterministic. Has a dry-run mode.
2. **Harness-native agent** (`npm run agent`, or `npm run agent-ui` for the web version) — the **DeepSeek model runs the harness agent loop** and orchestrates the workflow itself by calling tools we register (`label_caption_image` → judge reliability → `request_human_label` → `record_result`). This uses the harness's agent loop, tool registry, sessions, and system prompt — the parts that justify the framework.

```
npm run agent -- --caption "a QR code on a white background" --image data/example.png
```

**Web version** — watch the model's steps stream live and answer the human-label prompt in the browser:

```
npm run agent-ui        # then open http://localhost:5174
```

It has a **Mock** toggle (scripted model, no API cost) that always routes to a human, so you can try the whole loop — including the browser hand-off — for free.

**Batch mode** — upload a folder of images + a `caption.txt` (one caption per line, matched to images in order); each pair runs through the agent loop, deferred cases show the **image + caption side by side**, and a **scoreboard** tracks progress, **human-labeling cost ($10/label)**, and **AI cost** (from token usage):

```
npm run batch          # then open http://localhost:5175
```

There's a sample `caption.txt` in the repo root. Mock mode defers every other pair so you can watch the cost add up for free.

**Budget-aware routing:** set a **human budget** (dollars). The agent only routes a case to a human while budget remains — enforced *through the harness tool*: `request_human_label` returns `{"available": false}` once the budget is spent, and the model then records its own consensus label (flagged as an "AI fallback"). The scoreboard tracks human labels, AI fallbacks, and budget spent/remaining. This is a greedy online policy (spend as uncertain cases arrive); a value-ranked two-pass version is the next step.

The agent loop is verified **offline** (no API cost) with a scripted mock adapter:

```
npm run test:agent
```

Both write to the same `results/records.jsonl`, so records show up in the same UI table. The agent version needs a real key + balance (the orchestrator *is* the model, so it has no dry-run); use `test:agent` to see the loop run for free.

## Setup

Requires **Node 22+**.

```bash
npm install
npm run workflow
```

The workflow asks for your DeepSeek API key in the browser. CLI entry points can still use `cp .env.example .env` if you prefer environment-based setup.

## Usage

```bash
npm run eval -- --caption "a QR code on a white background" --image data/example.png
```

Options:

- `--caption "<text>"` — the caption to evaluate (required)
- `--image <path>` — a local `.png` / `.jpg` / `.jpeg` / `.webp` / `.gif` (required)
- `--strategy self-consistency|coin` — routing strategy (default `self-consistency`)
- `--samples <n>` — number of AI passes for self-consistency (default `2`)
- `--defer-prob <0..1>` — deferral probability for the `coin` strategy

Environment (`.env`):

- `DEEPSEEK_API_KEY` — required unless dry-running
- `EVAL_DRY_RUN=1` — skip the DeepSeek call and use a stub label (test the pipeline free)

Each run prints an evaluation record and appends it to `results/records.jsonl`.

### Example record

```json
{
  "timestamp": "2026-08-23T23:40:09.832Z",
  "caption": "a QR code on a white background",
  "imagePath": "/abs/path/results/images/ab12cd34.png",
  "strategy": "self-consistency",
  "ai": { "label": "match", "reason": "The image is a QR code on white.", "reasoning": "The image shows a square QR pattern…" },
  "samples": [
    { "label": "match", "reason": "…", "reasoning": "…" },
    { "label": "mismatch", "reason": "…", "reasoning": "…" }
  ],
  "reliable": false,
  "routingReason": "AI passes disagreed (match, mismatch) → unreliable, deferred to human",
  "deferredToHuman": true,
  "humanLabel": "match",
  "agreement": true
}
```

The label space is `match` | `mismatch` | `uncertain`. To change what the AI is
labeling (e.g. a different rubric or category set), edit `SYSTEM_PROMPT` and the
`Label` type in [`src/deepseek.ts`](src/deepseek.ts).

## Project layout

```
src/
  attachment-store.ts  # local image store for the vision request (ctx.attachments)
  deepseek.ts          # boots the harness + labels one caption-image pair
  evaluate.ts          # the eval loop: AI label → coin flip → human deferral
  cli.ts               # command-line entry point
data/example.png       # a sample image to try
```

## Roadmap

- [x] **Data preparation agent** — inspects an uploaded dataset (zip/folder), reads its README, reports what it contains (image-text pairs? silver? gold?), then extracts what the user chooses — including **multi-file joins by `ImageID`** (Open Images) into image-text pairs + `silverLabel` + `humanLabel`
- [x] Single-file extraction + interactive extraction agent (columns, missing-caption policy)
- [x] **Grilling agent (Step 2)** — interviews the user (one question at a time, options + recommended answers, grounded in real facts) to lock the data meaning + eval protocol; writes `PROTOCOL.md`
- [x] **Chained workflow** — `npm run workflow` runs Step 1 → Step 2 → Step 3 in one session (shared `src/flows.ts`)
- [x] **Step 3: HERO evaluation** — HERO implemented + numerically verified (EM calibration → bias-reduced µ̂; control variates → variance reduction; **µ̂ + a confidence interval**), wrapped in a reveal agent
- [x] **Real data mapped in** — OID Rated Image Captions v2 → HERO inputs ([`src/oid-adapter.ts`](src/oid-adapter.ts), `npm run hero:oid`); Step 3 auto-runs on it inside the workflow

## Step 3 — HERO evaluation (the reveal)

Only now — after the user understands their data (multiple noisy silver labelers, a scarce gold reference, features, prior rounds) — does the agent **introduce and explain HERO** as the method built for exactly this situation, then run it.

```
npm run hero           # then open http://localhost:5180
```

[HERO](HERO-manuscript.pdf) (History Enhanced RObust model evaluation) estimates the true model-performance rate **µ = E[Y]** from noisy per-labeler silver labels ([`src/hero.ts`](src/hero.ts)):
- **HERO-1 (bias↓):** an anchored EM learns each labeler's reliability (sensitivity α, specificity β) from historical gold, then a 1-D score equation solves for µ̂ on the current round.
- **HERO-2 (variance↓):** a control variate on a shared covariate (whose mean is precise from the large historical set) tightens the estimate.
- Reports **µ̂ with a 95% confidence interval** (sandwich SE) versus the biased majority-vote baseline.

**Verified numerically** against HERO's data-generating process (`npm run test:hero`) — over 150 Monte-Carlo replications, majority vote is badly biased (|bias| ≈ 0.23) while HERO-1 nearly eliminates it (≈ 0.002), HERO-2 further reduces variance, and the CIs cover µ. The prep + grilling steps quietly set this up; Step 3 is where it pays off.

> **Note:** the demo runs on synthetic data *shaped like* the user's (multiple heterogeneous labelers + a historical gold subset + a covariate), because HERO needs a **per-labeler silver matrix**, which the current single-`silverLabel` extraction doesn't yet produce. Mapping a real per-labeler benchmark into `HeroHistorical`/`HeroCurrent` is the remaining integration step.
- [x] Caption-image labeling via DeepSeek vision on the harness
- [x] Human-in-the-loop deferral + recorded agreement
- [x] Reasoning-trace capture + **self-consistency routing** (defer when passes disagree)
- [x] **Tool-calling agent loop** — the DeepSeek model orchestrates the steps via harness tools
- [x] **Batch evaluation** over a folder + a scoreboard (progress, human cost, AI cost)
- [x] **Budget-aware routing** — a human-labeling budget gates the `request_human_label` tool; once spent, uncertain cases fall back to the AI's own label
- [ ] **Judge the reasoning trace** directly (toward the full HERO method)
- [ ] **Value-ranked routing** — spend the budget on the *most* uncertain cases (two-pass), not greedily in order
- [ ] **Evaluate the router itself** against ground-truth labels

## Known limitations (v0)

- **No image downscaling.** The input must fit DeepSeek's vision limits
  (~1 MiB encoded, ≤640,000 px). Larger images error with a clear message — resize
  them first. Adding `sharp`-based downscaling is the natural next step.
- **One pair per run.** Batch evaluation over a dataset is a planned follow-up.
- **Self-consistency cost.** Each evaluation calls the model once per pass
  (default 2), so real runs cost ~N× a single label. Reasoning is left at the
  provider default; tune it in `bootEvalContext()` if you want cheaper/faster passes.
- **Pinned to `@deepseek-ai/dsh-*@0.1.1-rc.2`.** The harness is a developer preview
  with breaking changes between RCs; these versions are a known-consistent set.

## License

[MIT](LICENSE)
