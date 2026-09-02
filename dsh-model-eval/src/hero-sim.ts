/**
 * Synthetic data generator matching HERO's data-generating process, for verifying
 * the estimator. Items have a covariate X ~ N(0,1); the gold outcome is
 * Y ~ Bernoulli(σ(β0 + β1·X)); each labeler j reports Z = 1 with prob αⱼ when Y=1
 * and prob (1−βⱼ) when Y=0. Historical items route a fraction ρ to gold; current
 * items have no gold. The target is µ = E[Y] = E[σ(β0 + β1·X)].
 */

import type { Bit, HeroHistorical, HeroCurrent, SilverMatrix } from './hero.ts'

/** Deterministic PRNG (mulberry32) for reproducible simulations. */
export function makeRng(seed: number): () => number {
  let s = seed >>> 0
  return () => {
    s = (s + 0x6d2b79f5) >>> 0
    let t = s
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}
const randn = (rng: () => number) => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng())
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x))

export interface SimParams {
  N: number; n: number; J: number
  beta0: number; beta1: number
  rho: number // historical gold-label rate
  alphas: number[]; betas: number[] // per-labeler sensitivity / specificity
}

/** The estimand µ = E[σ(β0 + β1·X)], computed by large-sample Monte Carlo. */
export function trueMu(beta0: number, beta1: number, seed = 999, mc = 200000): number {
  const rng = makeRng(seed)
  let s = 0
  for (let i = 0; i < mc; i++) s += sigmoid(beta0 + beta1 * randn(rng))
  return s / mc
}

function drawRound(count: number, withGold: boolean, p: SimParams, rng: () => number): { silver: SilverMatrix; gold: (Bit | null)[]; x: number[]; y: Bit[] } {
  const silver: SilverMatrix = [], gold: (Bit | null)[] = [], x: number[] = [], y: Bit[] = []
  for (let i = 0; i < count; i++) {
    const xi = randn(rng)
    const yi: Bit = rng() < sigmoid(p.beta0 + p.beta1 * xi) ? 1 : 0
    const row: (Bit | null)[] = []
    for (let j = 0; j < p.J; j++) {
      const prob = yi === 1 ? p.alphas[j] : 1 - p.betas[j]
      row.push(rng() < prob ? 1 : 0)
    }
    x.push(xi); y.push(yi); silver.push(row)
    gold.push(withGold && rng() < p.rho ? yi : null)
  }
  return { silver, gold, x, y }
}

/** Generate one historical + current dataset, plus the current-round gold (for scoring). */
export function simulate(p: SimParams, seed: number): { hist: HeroHistorical; cur: HeroCurrent; curGold: Bit[] } {
  const rng = makeRng(seed)
  const h = drawRound(p.N, true, p, rng)
  const c = drawRound(p.n, false, p, rng)
  return { hist: { silver: h.silver, gold: h.gold, x: h.x }, cur: { silver: c.silver, x: c.x }, curGold: c.y }
}
