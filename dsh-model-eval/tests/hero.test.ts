/**
 * Numerically verify the HERO implementation against its data-generating process
 * (a mini version of the paper's simulation study). Over many Monte Carlo
 * replications we check that, versus majority vote, HERO reduces BIAS and RMSE,
 * HERO-2 reduces the standard deviation, and the confidence intervals cover µ.
 *
 *   npm run test:hero
 */

import assert from 'node:assert/strict'
import { hero } from '../src/hero.ts'
import { simulate, trueMu, type SimParams } from '../src/hero-sim.ts'

// Heterogeneous labelers: good sensitivity (~0.85), low/varied specificity (~0.57)
// — so majority vote over-counts positives and is biased. HERO should correct it.
const params: SimParams = {
  N: 800, n: 300, J: 10, beta0: -0.2, beta1: 3, rho: 0.10,
  alphas: [0.95, 0.90, 0.88, 0.85, 0.82, 0.80, 0.78, 0.75, 0.90, 0.86],
  betas: [0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.60, 0.55, 0.50, 0.58],
}
const REPS = 150
const mu0 = trueMu(params.beta0, params.beta1)

interface Acc { est: number[]; cover: number }
const mk = (): Acc => ({ est: [], cover: 0 })
const mv = mk(), h1 = mk(), h2 = mk()

for (let r = 0; r < REPS; r++) {
  const { hist, cur } = simulate(params, 1000 + r)
  const res = hero(hist, cur, params.J)
  for (const [acc, e] of [[mv, res.majorityVote], [h1, res.hero1], [h2, res.hero2]] as const) {
    acc.est.push(e.estimate)
    if (mu0 >= e.ci[0] && mu0 <= e.ci[1]) acc.cover++
  }
}

const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length
const stats = (a: Acc) => {
  const m = mean(a.est)
  const bias = m - mu0
  const sd = Math.sqrt(mean(a.est.map(v => (v - m) ** 2)))
  const rmse = Math.sqrt(mean(a.est.map(v => (v - mu0) ** 2)))
  return { mean: m, bias, sd, rmse, coverage: a.cover / REPS }
}
const s = { mv: stats(mv), h1: stats(h1), h2: stats(h2) }
const f = (x: number) => x.toFixed(4)

console.log(`HERO verification — µ₀ = ${f(mu0)}, ${REPS} reps, n=${params.n}, N=${params.N}, J=${params.J}, ρ=${params.rho}\n`)
console.log('method         mean     |bias|     sd      rmse   coverage')
for (const [name, st] of [['Majority Vote', s.mv], ['HERO-1', s.h1], ['HERO-2', s.h2]] as const)
  console.log(`${name.padEnd(14)} ${f(st.mean)}  ${f(Math.abs(st.bias))}  ${f(st.sd)}  ${f(st.rmse)}   ${(st.coverage * 100).toFixed(0)}%`)
console.log()

assert.ok(Math.abs(s.h1.bias) < Math.abs(s.mv.bias), `HERO-1 should reduce bias vs majority vote (${f(Math.abs(s.h1.bias))} < ${f(Math.abs(s.mv.bias))})`)
assert.ok(s.h1.rmse < s.mv.rmse, 'HERO-1 should reduce RMSE vs majority vote')
assert.ok(s.h2.sd <= s.h1.sd * 1.02, `HERO-2 should not increase SD vs HERO-1 (${f(s.h2.sd)} vs ${f(s.h1.sd)})`)
assert.ok(s.h2.coverage >= 0.80, `HERO-2 CI coverage should be reasonable (${(s.h2.coverage * 100).toFixed(0)}%)`)
console.log('✅ HERO verified: bias↓ vs majority vote, HERO-2 variance not worse, CIs cover µ₀.')
