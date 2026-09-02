/**
 * Tools for the Step 3 HERO agent (the "reveal"). The agent explains HERO in
 * light of what the user learned in Steps 1–2, then calls `run_hero` to compute
 * the estimate + confidence interval and the majority-vote baseline.
 *
 * Real per-labeler benchmark data would map to HeroHistorical/HeroCurrent here.
 * Until that mapping exists, the demo runs on a dataset shaped like the user's
 * (multiple heterogeneous silver labelers, a small historical gold subset, a
 * shared covariate) so they can see HERO work end-to-end.
 */

import { defineTool } from '@deepseek-ai/dsh-tools'
import type { ToolDefinition, JsonValue } from '@deepseek-ai/dsh-tools'
import { hero, type Estimate } from './hero.ts'
import { simulate, trueMu, type SimParams } from './hero-sim.ts'
import { buildOidPerModelInputs, buildOidPooledInputs, MODELS, type PerModelOptions } from './oid-adapter.ts'

export interface HeroRunResult {
  scenario: string
  numLabelers: number
  muTrue?: number
  majorityVote: Estimate
  hero1: Estimate
  hero2: Estimate
}
/** One model's row in a real-data (OID) per-model run. `truth` is null in deployment (no ground truth).
 *  alpha = calibrated sensitivity P(cheap="good" | truly good); beta = specificity P(cheap="not good" | truly not good). */
export interface HeroOidModelRow { model: string; truth: number | null; naiveCheap: number; hero1: Estimate; hero2: Estimate; alpha: number; beta: number }
/** Budget dashboard: what a HERO evaluation costs vs a full-precision human eval. */
/**
 * Cost model (per the paper): historical gold is a SUNK cost (you have it either way), so cost is
 * counted ONLY on the current round of n items. The current round needs NO gold — but you must
 * generate silver labels with an LLM/VLM (an AI cost). Compared to evaluating the round directly
 * by paying humans for gold:
 *   Human-only (direct gold eval) = n · costPerHuman           (label every current item by human)
 *   HERO                          = n · costPerAi + compute    (AI/VLM silver on every item; reuse history)
 *   saved                         = Human-only − HERO
 */
export interface HeroBudget {
  nItems: number            // items in the current evaluation round
  costPerHuman: number      // $ to human-label (gold) one item
  costPerAi: number         // $ to AI/VLM-label (silver) one item
  humanOnlyCost: number     // n · costPerHuman
  heroAiCost: number        // n · costPerAi
  heroComputeCost: number   // running the HERO estimator (negligible)
  heroTotalCost: number     // heroAiCost + heroComputeCost
  saved: number             // humanOnlyCost − heroTotalCost
  savedPct: number
  computeMs: number
}
/** The headline: ONE pooled estimate of the whole round's good-caption rate. */
export interface HeroPooled {
  truth: number | null // full-rating rate over all current captions; null in deployment (no ground truth)
  naive: Estimate      // uncorrected cheap-label rate + binomial CI (baseline)
  hero1: Estimate      // bias-reduced µ̂ + CI
  hero2: Estimate      // bias+variance-reduced µ̂ + CI
  curPairs: number     // captions pooled in the current round
}
export interface HeroOidResult {
  scenario: 'oid'
  /** 'validation' = our data has a full-rating truth to check HERO against;
   *  'deployment' = the user's real round has no ground truth (HERO's estimate stands alone). */
  mode: 'validation' | 'deployment'
  cheapRaters: number
  histPairs: number
  goldPairs: number
  curPairs: number
  pooled: HeroPooled
  rows: HeroOidModelRow[]
  budget: HeroBudget
}
export interface HeroDeps {
  /** Surface the finished (synthetic-demo) result to the UI. */
  onResult: (r: HeroRunResult) => void
  /** Surface the finished real-data (OID) per-model result to the UI. */
  onOidResult?: (r: HeroOidResult) => void
}
/** When present, the agent gets a `run_hero_oid` tool that runs HERO on the real OID data in `dir`. */
export interface HeroOidConfig { dir: string; options?: PerModelOptions; mode?: 'validation' | 'deployment'; costPerHuman?: number; costPerAi?: number }

const DEMO: SimParams = {
  N: 800, n: 300, J: 10, beta0: -0.2, beta1: 3, rho: 0.10,
  alphas: [0.95, 0.90, 0.88, 0.85, 0.82, 0.80, 0.78, 0.75, 0.90, 0.86],
  betas: [0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.60, 0.55, 0.50, 0.58],
}

export function createHeroTools(deps: HeroDeps, oid?: HeroOidConfig): ToolDefinition[] {
  const runTool = defineTool({
    name: 'run_hero',
    description:
      'Run the HERO estimator on the dataset and return the model-performance estimate µ̂ with a 95% confidence '
      + 'interval, alongside the majority-vote baseline. Call this once, after you have explained what HERO does.',
    parameters: { scenario: { type: 'string', description: 'Dataset to run on (currently "demo").' } },
    output: { schema: { type: 'object', additionalProperties: true, properties: {} }, render: (_a, v) => [{ type: 'text', text: JSON.stringify(v) }] },
    async execute(args) {
      const { hist, cur } = simulate(DEMO, 42)
      const res = hero(hist, cur, DEMO.J)
      const out: HeroRunResult = {
        scenario: args.scenario ?? 'demo',
        numLabelers: res.numLabelers,
        muTrue: trueMu(DEMO.beta0, DEMO.beta1),
        majorityVote: res.majorityVote,
        hero1: res.hero1,
        hero2: res.hero2,
      }
      deps.onResult(out)
      const pct = (e: Estimate) => `${(e.estimate * 100).toFixed(1)}% (95% CI ${(e.ci[0] * 100).toFixed(1)}–${(e.ci[1] * 100).toFixed(1)}%)`
      return {
        num_labelers: out.numLabelers,
        majority_vote: pct(out.majorityVote),
        hero1: pct(out.hero1),
        hero2: pct(out.hero2),
        ...(out.muTrue != null ? { true_value: `${(out.muTrue * 100).toFixed(1)}%` } : {}),
      } as Record<string, JsonValue>
    },
  })
  if (!oid) return [runTool]

  const pctE = (e: Estimate) => `${(e.estimate * 100).toFixed(1)}% (95% CI ${(e.ci[0] * 100).toFixed(1)}–${(e.ci[1] * 100).toFixed(1)}%)`
  const oidTool = defineTool({
    name: 'run_hero_oid',
    description:
      'Run HERO on the REAL OID Rated Image Captions data to estimate each caption model\'s true good-caption rate '
      + 'µ = P(caption is good). The current round is scored CHEAPLY (few raters); HERO calibrates that few-rater bias '
      + 'from historical full-rating gold and recovers the true rate with a 95% CI. Call once, after explaining HERO.',
    parameters: { model: { type: 'string', description: 'Optional single model id (e.g. "MODEL_2"); omit to run all four.' } },
    output: { schema: { type: 'object', additionalProperties: true, properties: {} }, render: (_a, v) => [{ type: 'text', text: JSON.stringify(v) }] },
    async execute(args) {
      // Costs count ONLY the current round. Cost to human-label one item and to AI/VLM-label one
      // item are user-supplied (fall back to $0.50 human, $0.002 AI). Historical gold = sunk, not counted.
      const COST_PER_HUMAN = oid.costPerHuman && oid.costPerHuman > 0 ? oid.costPerHuman : 0.50
      const COST_PER_AI = oid.costPerAi && oid.costPerAi > 0 ? oid.costPerAi : 0.002
      // Deployment: the user's current round has NO ground truth. We calibrate on the
      // historical gold and construct the CI from the cheap current labels only — never
      // peeking at a full-rating truth. Validation additionally reveals the hidden truth.
      const isDeployment = (oid.mode ?? 'validation') === 'deployment'
      const models = args.model ? [String(args.model)] : [...MODELS]
      const rows: HeroOidModelRow[] = []
      let cheapRaters = oid.options?.cheapRaters ?? 3
      let histPairs = 0, goldPairs = 0, curPairs = 0
      const t0 = Date.now()

      // Headline: ONE pooled estimate over the whole round (HERO's canonical summary).
      const pool = buildOidPooledInputs(oid.dir, oid.options ?? {})
      const poolRes = hero(pool.hist, pool.cur, 1)
      const nPool = pool.stats.curPairs
      const pNaive = pool.stats.naiveCheapRate
      const naiveSe = Math.sqrt((pNaive * (1 - pNaive)) / Math.max(1, nPool))
      const pooled: HeroPooled = {
        truth: isDeployment ? null : pool.stats.truthRate,
        naive: { estimate: pNaive, se: naiveSe, ci: [Math.max(0, pNaive - 1.96 * naiveSe), Math.min(1, pNaive + 1.96 * naiveSe)] },
        hero1: poolRes.hero1,
        hero2: poolRes.hero2,
        curPairs: nPool,
      }

      for (const m of models) {
        const inp = buildOidPerModelInputs(oid.dir, m, oid.options ?? {})
        const res = hero(inp.hist, inp.cur, 1)
        rows.push({ model: m, truth: isDeployment ? null : inp.stats.truthRate, naiveCheap: inp.stats.naiveCheapRate, hero1: res.hero1, hero2: res.hero2, alpha: res.labelers.alpha[0], beta: res.labelers.beta[0] })
        cheapRaters = inp.stats.cheapRaters
        histPairs = inp.stats.histPairs; goldPairs = inp.stats.histGoldPairs; curPairs = inp.stats.curPairs
      }
      const computeMs = Date.now() - t0

      // Cost model over the current round of n items (historical gold = sunk, not counted):
      //   Human-only = n · costHuman   (evaluate the round by paying humans for gold)
      //   HERO       = n · costAi + compute   (AI/VLM silver on every item; reuse historical gold)
      const nItems = nPool
      const humanOnlyCost = nItems * COST_PER_HUMAN
      const heroAiCost = nItems * COST_PER_AI
      const heroComputeCost = (computeMs / 1000) * 0.0001   // ~$0.0001/s of estimator compute (negligible)
      const heroTotalCost = heroAiCost + heroComputeCost
      const budget: HeroBudget = {
        nItems,
        costPerHuman: COST_PER_HUMAN, costPerAi: COST_PER_AI,
        humanOnlyCost, heroAiCost, heroComputeCost, heroTotalCost,
        saved: humanOnlyCost - heroTotalCost,
        savedPct: humanOnlyCost > 0 ? (humanOnlyCost - heroTotalCost) / humanOnlyCost : 0,
        computeMs,
      }
      const out: HeroOidResult = { scenario: 'oid', mode: oid.mode ?? 'validation', cheapRaters, histPairs, goldPairs, curPairs, pooled, rows, budget }
      deps.onOidResult?.(out)
      return {
        mode: out.mode,
        headline_good_caption_rate: pctE(pooled.hero1),
        naive_baseline: pctE(pooled.naive),
        ...(isDeployment ? { ground_truth: 'none — deployment round has no gold; CI constructed from cheap labels + historical calibration' } : { full_rating_truth: `${((pooled.truth ?? 0) * 100).toFixed(1)}%` }),
        pooled_captions: nPool,
        cheap_raters: cheapRaters,
        gold_pairs: goldPairs,
        human_only_cost: `$${budget.humanOnlyCost.toFixed(0)}`,
        hero_cost: `$${budget.heroTotalCost.toFixed(0)} (AI silver on ${budget.nItems.toLocaleString()} items)`,
        saved: `$${budget.saved.toFixed(0)} (${(budget.savedPct * 100).toFixed(0)}%)`,
        by_model_breakdown: Object.fromEntries(rows.map(r => [r.model, {
          ...(isDeployment ? {} : { truth: `${((r.truth ?? 0) * 100).toFixed(1)}%` }),
          naive_cheap: `${(r.naiveCheap * 100).toFixed(1)}%`,
          hero1: pctE(r.hero1),
        }])),
      } as Record<string, JsonValue>
    },
  })
  return [runTool, oidTool]
}
