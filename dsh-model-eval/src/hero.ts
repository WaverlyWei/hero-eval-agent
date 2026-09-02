/**
 * HERO — History Enhanced RObust model evaluation (Wang et al.).
 * Estimates µ = E[Y] (the true model-performance rate, Y = scarce binary gold)
 * from noisy per-labeler silver labels, using historical gold to calibrate each
 * labeler's reliability. Implements:
 *
 *   HERO-1 (bias reduction): estimate each labeler's sensitivity αⱼ = P(Z=1|Y=1)
 *     and specificity βⱼ = P(Z=0|Y=0) from HISTORICAL data via an anchored EM
 *     (observed gold pins the responsibilities), then solve the 1-D score equation
 *     Σ ψᵢ(µ) = 0 on the CURRENT data with (α̂,β̂) fixed.
 *   HERO-2 (variance reduction): a score-based control variate using a covariate X
 *     shared with the (large) historical data, whose mean m̂ₓ is high-precision:
 *     γ̂ = Cov(X,ψ̂)/Var(X); solve Σ ψᵢ(µ) = n·γ̂(X̄ − m̂ₓ).
 *   Confidence interval: sandwich SE. Since ψ′ᵢ(µ) = −ψᵢ², se₁ = 1/√(Σ ψᵢ²);
 *     HERO-2 uses the control-variate residual rᵢ = ψᵢ − γ̂(Xᵢ − X̄): se₂ = √(Σ rᵢ²)/Σ ψᵢ².
 *   Baseline: majority vote.
 *
 * (α,β) are treated as fixed after historical calibration, valid because N ≫ n.
 */

export type Bit = 0 | 1
/** silver[i][j] ∈ {0,1}, or null when labeler j did not label item i. */
export type SilverMatrix = (Bit | null)[][]

export interface HeroHistorical { silver: SilverMatrix; gold: (Bit | null)[]; x: number[] }
export interface HeroCurrent { silver: SilverMatrix; x: number[] }
export interface LabelerParams { alpha: number[]; beta: number[] }
export interface Estimate { estimate: number; se: number; ci: [number, number] }
export interface HeroResult { numLabelers: number; labelers: LabelerParams; majorityVote: Estimate; hero1: Estimate; hero2: Estimate }

const EPS = 1e-6
const clamp = (x: number, lo = EPS, hi = 1 - EPS) => Math.min(hi, Math.max(lo, x))
const mean = (a: number[]) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0)

/** log ℓᵢ(1) and log ℓᵢ(0): the log-likelihood of item i's silver labels under Y=1 / Y=0. */
function logLiks(row: (Bit | null)[], a: number[], b: number[]): { l1: number; l0: number } {
  let l1 = 0, l0 = 0
  for (let j = 0; j < row.length; j++) {
    const z = row[j]
    if (z == null) continue
    const aj = clamp(a[j]), bj = clamp(b[j])
    l1 += z === 1 ? Math.log(aj) : Math.log(1 - aj)
    l0 += z === 1 ? Math.log(1 - bj) : Math.log(bj)
  }
  return { l1, l0 }
}

/** Estimate (αⱼ, βⱼ) from historical data via anchored EM (gold pins responsibilities). */
function calibrate(hist: HeroHistorical, J: number, maxIter = 200, tol = 1e-6): LabelerParams {
  const { silver, gold } = hist
  const N = silver.length
  const goldIdx = [...gold.keys()].filter(i => gold[i] != null)

  // Initialize from the gold-labeled subset (Laplace-smoothed).
  let mu = clamp((goldIdx.reduce((s, i) => s + (gold[i] as number), 0) + 1) / (goldIdx.length + 2))
  const alpha = new Array<number>(J).fill(0.8)
  const beta = new Array<number>(J).fill(0.8)
  for (let j = 0; j < J; j++) {
    let apos = 1, aden = 2, bneg = 1, bden = 2
    for (const i of goldIdx) {
      const z = silver[i][j]; if (z == null) continue
      if (gold[i] === 1) { aden++; if (z === 1) apos++ }
      else { bden++; if (z === 0) bneg++ }
    }
    alpha[j] = clamp(apos / aden); beta[j] = clamp(bneg / bden)
  }

  const p = new Array<number>(N).fill(0) // responsibilities P(Yᵢ=1 | data)
  for (let iter = 0; iter < maxIter; iter++) {
    // E-step
    const logitMu = Math.log(mu / (1 - mu))
    for (let i = 0; i < N; i++) {
      if (gold[i] != null) { p[i] = gold[i] as number; continue }
      const { l1, l0 } = logLiks(silver[i], alpha, beta)
      p[i] = 1 / (1 + Math.exp(-(logitMu + l1 - l0))) // σ(logit(µ) + logℓ1 − logℓ0)
    }
    // M-step (Laplace-smoothed)
    const muNew = clamp(mean(p))
    let maxDelta = Math.abs(muNew - mu)
    mu = muNew
    for (let j = 0; j < J; j++) {
      let apos = 1, aden = 2, bneg = 1, bden = 2
      for (let i = 0; i < N; i++) {
        const z = silver[i][j]; if (z == null) continue
        apos += p[i] * z; aden += p[i]
        bneg += (1 - p[i]) * (1 - z); bden += (1 - p[i])
      }
      const na = clamp(apos / aden), nb = clamp(bneg / bden)
      maxDelta = Math.max(maxDelta, Math.abs(na - alpha[j]), Math.abs(nb - beta[j]))
      alpha[j] = na; beta[j] = nb
    }
    if (maxDelta < tol) break
  }
  return { alpha, beta }
}

/** Per-item score ψᵢ(µ) = (ℓ1−ℓ0)/(µℓ1+(1−µ)ℓ0), computed scale-free for stability. */
function scores(cur: SilverMatrix, a: number[], b: number[], mu: number): number[] {
  return cur.map((row) => {
    const { l1, l0 } = logLiks(row, a, b)
    const m = Math.max(l1, l0)
    const r1 = Math.exp(l1 - m), r0 = Math.exp(l0 - m)
    const d = mu * r1 + (1 - mu) * r0
    return (r1 - r0) / d
  })
}

/** Solve Σ ψᵢ(µ) = target for µ ∈ (0,1). G(µ) is strictly decreasing (ψ′ = −ψ²), so bisect. */
function solveMu(cur: SilverMatrix, a: number[], b: number[], target: number): number {
  const G = (mu: number) => scores(cur, a, b, mu).reduce((s, v) => s + v, 0) - target
  let lo = EPS, hi = 1 - EPS, glo = G(lo), ghi = G(hi)
  if (glo <= 0) return lo
  if (ghi >= 0) return hi
  for (let k = 0; k < 100; k++) {
    const mid = (lo + hi) / 2, gm = G(mid)
    if (gm > 0) { lo = mid; glo = gm } else { hi = mid; ghi = gm }
    if (hi - lo < 1e-9) break
  }
  return (lo + hi) / 2
}

const ci = (estimate: number, se: number): Estimate => ({ estimate, se, ci: [Math.max(0, estimate - 1.96 * se), Math.min(1, estimate + 1.96 * se)] })

function majorityVote(cur: SilverMatrix): Estimate {
  const votes = cur.map((row) => {
    const vals = row.filter((z): z is Bit => z != null)
    return vals.length && mean(vals) >= 0.5 ? 1 : 0
  })
  const p = mean(votes), n = votes.length
  return ci(p, Math.sqrt((p * (1 - p)) / Math.max(1, n)))
}

/** Run HERO: calibrate on historical, estimate µ on current, with CIs and a majority-vote baseline. */
export function hero(hist: HeroHistorical, cur: HeroCurrent, numLabelers?: number): HeroResult {
  const J = numLabelers ?? Math.max(cur.silver[0]?.length ?? 0, hist.silver[0]?.length ?? 0)
  const { alpha, beta } = calibrate(hist, J)
  const n = cur.silver.length

  // HERO-1
  const mu1 = solveMu(cur.silver, alpha, beta, 0)
  const psi1 = scores(cur.silver, alpha, beta, mu1)
  const info = psi1.reduce((s, v) => s + v * v, 0) // Σ ψ² = −Σ ψ′ (the Hessian)
  const hero1 = ci(mu1, info > 0 ? 1 / Math.sqrt(info) : 0)

  // HERO-2: control variate on the covariate X
  const xbar = mean(cur.x), mX = mean(hist.x)
  const vx = mean(cur.x.map(x => (x - xbar) ** 2))
  const cov = mean(cur.x.map((x, i) => (x - xbar) * psi1[i]))
  const gamma = vx > EPS ? cov / vx : 0
  const mu2 = solveMu(cur.silver, alpha, beta, n * gamma * (xbar - mX))
  const psi2 = scores(cur.silver, alpha, beta, mu2)
  const info2 = psi2.reduce((s, v) => s + v * v, 0)
  const resid = psi2.map((v, i) => v - gamma * (cur.x[i] - xbar))
  const varNum = resid.reduce((s, v) => s + v * v, 0)
  const hero2 = ci(mu2, info2 > 0 ? Math.sqrt(varNum) / info2 : 0)

  return { numLabelers: J, labelers: { alpha, beta }, majorityVote: majorityVote(cur.silver), hero1, hero2 }
}
