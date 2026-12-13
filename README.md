<div align="center">

# HERO Eval Agent

**Accepted at NeurIPS 2026.**

[Paper](https://arxiv.org/abs/2606.29784) |
[NeurIPS Poster](https://neurips.cc/virtual/2026/loc/atlanta/poster/139720)

### From human ratings to statistically principled model evaluation

HERO Eval Agent is an interactive research-software prototype for **History-Enhanced RObust Model Evaluation (HERO)**. It guides a benchmark through data preparation, a short evaluation-design interview, and a HERO estimate with uncertainty and cost diagnostics.

<p>
  <a href="https://neurips.cc/virtual/2026/loc/atlanta/poster/139720"><img alt="NeurIPS 2026" src="https://img.shields.io/badge/NeurIPS-2026-7650AD"></a>
  <a href="https://arxiv.org/abs/2606.29784"><img alt="Paper: arXiv 2606.29784" src="https://img.shields.io/badge/paper-arXiv%3A2606.29784-b31b1b"></a>
  <a href="dsh-model-eval/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-111827"></a>
  <img alt="Node 22+" src="https://img.shields.io/badge/node-22%2B-339933">
  <img alt="Mock mode available" src="https://img.shields.io/badge/mock%20mode-free%20local%20run-0f9d58">
</p>

<p>
  <a href="#demo"><b>Demo</b></a>
  ·
  <a href="#quick-start"><b>Quick Start</b></a>
  ·
  <a href="#open-images-examples"><b>Examples</b></a>
  ·
  <a href="#how-it-works"><b>How It Works</b></a>
  ·
  <a href="#method-and-paper"><b>Method</b></a>
  ·
  <a href="#citation"><b>Citation</b></a>
</p>

</div>

## Demo

<p align="center">
  <img src="docs/assets/hero-demo.gif" alt="HERO Eval Agent workflow demo: data preparation, grilling, and the HERO estimate with a 95% confidence interval." width="900">
</p>

A looping walkthrough of the agent's three stages — **data preparation → grilling → HERO estimate** — ending on the estimate and its 95% confidence interval, in the app's minimal workflow UI. No local address or browser URL is shown.

## Quick Start

Requires **Node 22+**.

```bash
cd dsh-model-eval
npm install
npm run workflow
```

`npm run workflow` opens the local browser UI automatically.

### Try It In About 60 Seconds

1. Choose **Validation**.
2. Click **Proceed with the Open Images data in this repository**.
3. Turn on **Mock** for a free local run, or paste a DeepSeek API key on the landing page.
4. Click **Start workflow**.

Mock mode runs the workflow without API cost; the generated files and estimates are still written locally. A pasted API key is kept in memory for that run only and is not written to `.env`, Git, or the repository.

## Open Images Examples

<p align="center">
  <img src="docs/assets/open-images-examples.jpg" alt="Four bundled Open Images mini-sample examples with image IDs 000a1, 000b2, 000c3, and 000d4." width="820">
</p>

The default validation flow uses Open Images-style image-text data with machine-generated labels, human-verified labels, and localized narrative captions. The small preview above comes from the bundled `open-images-mini` sample used to exercise that parser; the full validation path uses the Open Images Rated Image Captions benchmark tracked in this repository.

Dataset sources: [Open Images Dataset V7](https://storage.googleapis.com/openimages/web/index.html) and [Localized Narratives](https://google.github.io/localized-narratives/).

## What It Does

HERO Eval Agent turns model-evaluation data into a clearer statistical workflow. It inspects and standardizes benchmark data, asks a short grilling/interview sequence to identify the estimand and labeling setup, then runs HERO to produce performance estimates, confidence intervals, diagnostics where the data support them, and a labeling-cost comparison.

The default validation path uses the **Open Images Rated Image Captions** benchmark tracked in this repository. Users can also upload their own `.zip` for data preparation and protocol design; true multi-labeler HERO is supported through the long-table interface described below.

## How It Works

|  | Stage | Purpose | Main output |
|---:|---|---|---|
| 1 | **Data Preparation** | Inspect and standardize benchmark data; detect image-text pairs, silver labels, and human/gold ratings. | `cleaned/dataset.jsonl` |
| 2 | **Grilling** | Clarify the estimand, labeling mechanism, available gold, historical rounds, and covariates. | `PROTOCOL.md` |
| 3 | **HERO Evaluation** | Estimate performance with uncertainty; compare against naive baselines and labeling cost. | Estimate, 95% CI, dashboard |

```text
Raw benchmark
    |
    v
Data Preparation -> Grilling -> HERO Evaluation
    |                 |              |
    v                 v              v
dataset.jsonl     PROTOCOL.md    estimate + CI + cost dashboard
```

## What You Get

| Output | When available |
|---|---|
| HERO performance estimate | OID workflow and multi-labeler table workflow |
| 95% confidence interval | HERO runs |
| Per-model evaluation | OID workflow and `hero:oid` |
| Labeler sensitivity/specificity | True multi-labeler long tables with `labeler_id` |
| Evaluation cost dashboard | Web workflow |
| Cleaned dataset and protocol notes | Web workflow and individual prep/grill stages |

## Why HERO?

Standard evaluation often treats each evaluation round as isolated. HERO is designed for repeated evaluation settings where historical gold labels, noisy silver labels, evaluator behavior, and item features can carry information into the next round.

|  | Standard evaluation | HERO |
|---|---|---|
| Historical evaluation information | Often discarded or summarized informally | Reused for calibration where assumptions/data support it |
| Evaluator reliability | Limited modeling | Explicitly accommodated through labeler reliability |
| Statistical uncertainty | Varies by workflow | Reported as a confidence interval |
| New labeling burden | Potentially high | Potentially reduced by reusing history and cheaper current-round labels |

## Bring Your Own Benchmark

The web workflow accepts a dataset `.zip` and runs the same inspection/preparation/grilling flow. For the most useful run, include tabular annotations with image-text pairs and evaluation labels.

| Data element | Status | How the current code detects it |
|---|---|---|
| Image reference or image ID | Required for image-text benchmarks | columns like `image`, `image_id`, `filename`, `path`, `url`, or `id` |
| Caption/text field | Required | columns like `caption`, `text`, `description`, `narrative`, `prompt`, or `title` |
| Silver/model label | Recommended | files or columns with `silver`, `model`, `machine`, `ai`, `lm`, `predicted`, label/score signals |
| Human/gold label | Recommended for evaluation | files or columns with `human`, `gold`, `annotator`, `expert`, `verified`, or ground-truth signals |
| Human rating aggregates | Supported | rating columns such as average rating, count ratings, or count good ratings |
| Class-name map | Optional | class-description files mapping IDs to display names |

Supported annotation formats for the cleaner are CSV, TSV, JSON, JSONL, and NDJSON. Multi-file joins by an image key are supported for Open-Images-style datasets.

Important implementation note: arbitrary `.zip` datasets are currently used for real data preparation and protocol design. The web HERO stage runs the real OID adapter when OID split files are present; otherwise it uses a synthetic HERO demo shaped like the prepared dataset. For real multi-labeler HERO on your own data, use the long-table command below.

## Multi-Labeler Evaluation

For true multi-labeler HERO, provide a long table where each row is one item-labeler observation:

| Column | Required | Meaning |
|---|---:|---|
| `item_id` | yes | item/image/example identifier |
| `labeler_id` | yes | rater, worker, model, vendor, or judge identifier |
| `silver` | yes | cheap/noisy label; accepts values such as `1/0`, `good/bad`, `yes/no`, `true/false` |
| `gold` | recommended | trusted label for historical calibration rows |
| `round` | optional | values like `hist`, `train`, `past`, or `prior` mark historical rows |
| `x` | optional | covariate for HERO-2 variance reduction |

Columns are auto-detected and can be overridden:

```bash
npm run hero:table -- benchmark_samples/multilabeler-demo.csv
npm run hero:table -- your-table.csv --item item_id --labeler labeler_id --silver silver --gold gold --round round --x x
```

## Method And Paper

HERO stands for **History-Enhanced RObust Model Evaluation**. The method uses historical gold annotations to calibrate noisy silver labelers and, when covariates are available, stabilize the estimator using information measured with high precision in the historical data.

In the current implementation:

- **HERO-1** estimates labeler reliability from historical gold and corrects bias in current-round silver labels.
- **HERO-2** adds a covariate/control-variate adjustment to reduce variance when useful covariates are available.
- OID validation demonstrates the workflow on real Open Images caption-rating data.
- Long-table evaluation supports genuine per-labeler sensitivity/specificity diagnostics.

Paper:

> Xinrui Ruan, Zhenyu Zhao, Waverly Wei, Yueshan Zhang, Zeyu Zheng, Sui Huang, and Jingshen Wang.
> [HERO: Improving the Reliability and Sensitivity of Generative Model Evaluation Using Historical Data](https://arxiv.org/abs/2606.29784). arXiv:2606.29784, 2026.

## Advanced Usage

Run from `dsh-model-eval/`.

| Command | Purpose |
|---|---|
| `npm run workflow` | Full browser workflow: prep -> grill -> HERO |
| `npm run prep` | Data-preparation agent only |
| `npm run grill` | Grilling/protocol agent only |
| `npm run hero` | HERO reveal/evaluation UI only |
| `npm run hero:oid` | CLI HERO run on OID data |
| `npm run hero:table -- benchmark_samples/multilabeler-demo.csv` | CLI true multi-labeler HERO demo |
| `npm run test:hero` | Numerical checks for the HERO estimator |
| `npm run test:table` | Checks for the long-table adapter |
| `npm run agent-ui` | Caption-image labeling agent UI |
| `npm run batch` | Batch caption-image evaluation UI |

See [dsh-model-eval/README.md](dsh-model-eval/README.md) for the full harness-level walkthrough and implementation details.

## Citation

HERO paper:

```bibtex
@misc{ruan2026hero,
  title = {HERO: Improving the Reliability and Sensitivity of Generative Model Evaluation Using Historical Data},
  author = {Ruan, Xinrui and Zhao, Zhenyu and Wei, Waverly and Zhang, Yueshan and Zheng, Zeyu and Huang, Sui and Wang, Jingshen},
  year = {2026},
  eprint = {2606.29784},
  archivePrefix = {arXiv},
  primaryClass = {stat.ME},
  doi = {10.48550/arXiv.2606.29784},
  url = {https://arxiv.org/abs/2606.29784}
}
```

Open Images and caption/narrative annotations:

```bibtex
@article{OpenImages,
  author = {Alina Kuznetsova and Hassan Rom and Neil Alldrin and Jasper Uijlings and Ivan Krasin and Jordi Pont-Tuset and Shahab Kamali and Stefan Popov and Matteo Malloci and Alexander Kolesnikov and Tom Duerig and Vittorio Ferrari},
  title = {The Open Images Dataset V4: Unified image classification, object detection, and visual relationship detection at scale},
  year = {2020},
  journal = {IJCV}
}

@inproceedings{OpenImagesLocNarr,
  author = {Jordi Pont-Tuset and Jasper Uijlings and Soravit Changpinyo and Radu Soricut and Vittorio Ferrari},
  title = {Connecting Vision and Language with Localized Narratives},
  booktitle = {ECCV},
  year = {2020}
}
```
