# Evaluation Notes — caption-quality-mini

## Glossary

- **Row / item** — one caption produced by the model for one image, e.g. `"a cat on the grass"`, `"a camera on a table"`, `"people playing a game"`.
- **Silver label** — an automatic, large-scale judgment of caption quality: `good` or `bad`. Produced by **one deterministic source** (a single automatic judge), so its noise is roughly uniform across rows. Silver is a **cheap proxy** used to scale up coverage to many rows.
- **Gold label** — a **human numeric quality score** between 0 and 1 (observed: `0.9`, `0.75`, `0.5`, `0.25`). Gold is the **trusted reference / ground truth** for the true quality of that caption. Gold is scarce (4 rows), silver is plentiful.
- The two scales differ: silver is categorical (`good`/`bad`), gold is continuous (0–1), so they never literally match. The human score `0.5` (e.g. `"people playing a game"`) is the ambiguous middle — right at the boundary between good and bad.

## What we understand

1. **Target number** — the user wants to estimate the **true average caption quality on a 0–1 scale** for the model's output over the population of captions it was evaluated on (a point estimate, with its uncertainty).
2. **Silver source** — one source, fairly consistent; no need to model per-labeler reliability.
3. **Gold role** — gold human scores are the trusted truth; silver is only a proxy to extend coverage.
4. **Main worry** — **bias and precision matter roughly equally**: silver could be systematically optimistic/pessimistic, AND the 4-row gold sample makes any estimate wobble. The protocol must protect against both.
5. **Extra features** — none; each row has only text + silver + gold. We cannot explain *why* silver errs, only *how often*.
6. **Prior rounds** — none; this is the first evaluation round. No historical gold to borrow from.

## Dataset facts (from `cleaned/dataset.jsonl`)

- 4 rows total; every row has text, a silver label, and a human label (no missing fields).
- Silver values: `good`, `bad` (binary).
- Human values: `0.9`, `0.25`, `0.5`, `0.75` (continuous 0–1).
- Silver and gold are on different scales; exact agreement is undefined/0. Noted disagreement examples:
  - `"a cat on the grass"` — silver `good`, human `0.9` (consistent, high quality).
  - `"a camera on a table"` — silver `good`, human `0.25` (silver over-optimistic).
  - `"people playing a game"` — silver `bad`, human `0.5` (boundary case).

## Protocol

- **Ground truth** — the human 0–1 score. It is the reference for truth; silver is never treated as truth.
- **Metric** — the **mean human quality score (0–1)** of the model's captions on the target population, estimated from silver (plentiful) and gold (scarce). Report it as a **point estimate plus an uncertainty interval**.
- **Threshold** — the implicit good/bad boundary sits at **0.5** on the human scale (matching the silver `good`/`bad` split). The mean is the primary metric; if a "share of good captions" is ever needed, `score ≥ 0.5` is the natural rule.
- **Human budget** — currently **4 gold rows**. Gold is scarce and expensive; the protocol must state how many additional human labels would be needed to reach a target precision (to be decided with the user before finalizing sample size).
- **Success bar** — the final estimate must (a) correct for possible systematic silver bias rather than trusting silver's raw mean, and (b) honestly reflect the small gold sample in its uncertainty (a wide, calibrated interval is acceptable; a falsely narrow one is not).
- **Output** — `PROTOCOL.md` (this file) documenting the locked decisions, plus the estimated mean quality with its uncertainty interval and the reasoning for any additional gold labels collected.
