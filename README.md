# HERO Eval Agent

An interactive **model-evaluation agent** for **HERO — History-Enhanced RObust Model Evaluation**
(Ruan, X., Zhao, Z., Wei, W., Zhang, Y., Zheng, Z., Huang, S., & Wang, J., 2026;
[arXiv:2606.29784](https://arxiv.org/abs/2606.29784)), built on the DeepSeek Harness.

The agent walks you through three steps in one run:

1. **Data preparation** — inspect an uploaded benchmark, report what's inside, and extract a clean dataset.
2. **Grilling** — a short interview so you understand your data and estimand.
3. **HERO** — estimate your model's true rate with a confidence interval, plus a cost dashboard.

## Quickstart

```bash
cd dsh-model-eval
npm install
npm run workflow            # opens the workflow UI in your browser
```

In the app: choose **Validation** and click **Proceed with the Open Images data in this repository**, or upload
your own dataset `.zip` for a custom run. Paste your DeepSeek API key on the landing page, or use Mock for a free run.
Deployment mode always asks for your own `.zip`.
`Mock (free)` mode runs the whole workflow with no API key; the files and estimates are real.

## Two demos

- **Web workflow (OID):** `npm run workflow` → validate on the provided OID benchmark.
  Note: OID has no per-rater labeler IDs, so it demos the pipeline with the crowd as a single aggregated labeler.
- **True multi-labeler HERO:** real data with a `labeler_id` column is supported directly —

  ```bash
  npm run hero:table -- benchmark_samples/multilabeler-demo.csv
  ```

  recovers µ and each labeler's sensitivity/specificity. See `src/labeler-adapter.ts`.

## Other entry points

- `npm run hero:oid` — HERO on the real OID data (CLI); `--mode per-model` for the per-model breakdown.
- `npm run test:hero`, `npm run test:table` — numerical checks of the estimator + adapter.

See [`dsh-model-eval/README.md`](dsh-model-eval/README.md) for full details.

> The DeepSeek API key is **not** in this repo. The workflow lets each user paste a key into the local
> landing page for that run only. Historical gold in OID is reused as a sunk cost; the cost dashboard counts
> only current-round labeling (human vs AI/VLM).
