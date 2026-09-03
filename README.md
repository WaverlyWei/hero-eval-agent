<div align="center">

# HERO Eval Agent

**History-Enhanced RObust Model Evaluation** in one local browser workflow.

Prepare a benchmark, understand the evaluation protocol, then run HERO to estimate a model's true quality rate with a confidence interval and cost dashboard.

<p>
  <a href="https://arxiv.org/abs/2606.29784"><img alt="arXiv paper" src="https://img.shields.io/badge/arXiv-2606.29784-b31b1b?style=for-the-badge"></a>
  <img alt="Node 22+" src="https://img.shields.io/badge/Node-22%2B-339933?style=for-the-badge&logo=nodedotjs&logoColor=white">
  <img alt="DeepSeek Harness" src="https://img.shields.io/badge/DeepSeek-Harness-4c6fff?style=for-the-badge">
  <img alt="Mock mode" src="https://img.shields.io/badge/Mock_Mode-Free_Run-0f9d58?style=for-the-badge">
  <img alt="License MIT" src="https://img.shields.io/badge/License-MIT-111827?style=for-the-badge">
</p>

<p>
  <a href="#quickstart"><b>Quickstart</b></a>
  ·
  <a href="#what-it-does"><b>What it does</b></a>
  ·
  <a href="#demos"><b>Demos</b></a>
  ·
  <a href="#research-context"><b>Research</b></a>
</p>

<img src="docs/assets/hero-eval-agent-demo.gif" alt="Animated demo recording of the HERO Eval Agent workflow: choose repo data, paste an API key, run the three-agent workflow, and view HERO results." width="900">

</div>

## Quickstart

```bash
cd dsh-model-eval
npm install
npm run workflow
```

`npm run workflow` opens the browser automatically. From the landing page, choose **Validation** and click **Proceed with the Open Images data in this repository**, or upload your own dataset `.zip`.

Paste a DeepSeek API key on the landing page to run the real agents, or turn on **Mock** for a free local run. The pasted key stays in memory for that run only; it is not written to `.env`, Git, or the repository.

## What It Does

HERO Eval Agent walks through the whole evaluation story in one run:

| Step | Agent | Output |
|---|---|---|
| 1 | **Data preparation** | Inspects the benchmark, detects image-text pairs, joins labels, and writes `dataset.jsonl`. |
| 2 | **Grilling** | Interviews you one question at a time so the estimand and protocol are clear. |
| 3 | **HERO** | Estimates the model's true good-caption rate with a 95% confidence interval and labeling-cost comparison. |

The default validation path uses the Open Images Rated Image Captions data tracked in this repository. Deployment mode always asks for your own `.zip`, so a real evaluation round does not accidentally reuse validation data.

## Demos

**Web workflow on Open Images**

```bash
npm run workflow
```

Use the repository data option for the fastest walkthrough. OID has no per-rater labeler IDs, so this demo treats the crowd as one aggregated labeler.

**True multi-labeler HERO**

```bash
npm run hero:table -- benchmark_samples/multilabeler-demo.csv
```

Runs HERO on a table with a real `labeler_id` column and recovers the target rate plus each labeler's sensitivity and specificity.

## Research Context

This repo implements an interactive agent for **HERO: History-Enhanced RObust Model Evaluation**:

> Ruan, X., Zhao, Z., Wei, W., Zhang, Y., Zheng, Z., Huang, S., & Wang, J. (2026).
> [HERO: Improving the Reliability and Sensitivity of Generative Model Evaluation Using Historical Data](https://arxiv.org/abs/2606.29784).

HERO uses historical gold labels to calibrate noisy, plentiful silver labels in the current round. The result is a bias-reduced estimate of the true model-performance rate, with a confidence interval, at much lower current-round labeling cost.

## More Entry Points

- `npm run hero:oid` — HERO on the OID data from the command line.
- `npm run test:hero` — numerical checks of the HERO estimator.
- `npm run test:table` — checks for the multi-labeler table adapter.
- `npm run prep`, `npm run grill`, `npm run hero` — run each workflow stage separately.

See [dsh-model-eval/README.md](dsh-model-eval/README.md) for the full technical walkthrough.
