/**
 * Run HERO on the REAL OID Rated Image Captions v2 data.
 *
 *   npm run hero:oid -- [--dir <folder>] [--good 0.5] [--gold-raters 10] [--limit N]
 *
 * Prints, on the current (dev+test) evaluation set:
 *   • µ̂ = E[Y] (rate of well-captionable images): majority vote vs HERO-1 vs HERO-2, each ±95% CI
 *   • each model's calibrated reliability αⱼ (sensitivity) / βⱼ (specificity)
 *   • each model's good-caption rate: naive mean ±95% CI, and the HERO-implied rate
 */

import process from 'node:process'
import { existsSync } from 'node:fs'
import { join } from 'node:path'
import { buildOidHeroInputs, buildOidPerModelInputs, MODELS } from './oid-adapter.ts'
import { hero } from './hero.ts'

function arg(name: string): string | undefined {
  const i = process.argv.indexOf(name)
  return i !== -1 ? process.argv[i + 1] : undefined
}
const pct = (x: number) => (x * 100).toFixed(1) + '%'
const num = (x: number) => x.toFixed(3)

function resolveDir(): string {
  const explicit = arg('--dir')
  if (explicit) return explicit
  const candidates = [
    join(process.cwd(), '..', 'benchmark data', 'OID-rated-image-caption_v2_oid.rated-image-captions.v2'),
    join(process.cwd(), 'benchmark data', 'OID-rated-image-caption_v2_oid.rated-image-captions.v2'),
    join(process.cwd(), 'datasets', 'oid-rated-captions'),
  ]
  const hit = candidates.find(d => existsSync(join(d, 'OID-rated-image-captions.v2.train.tsv')))
  if (!hit) {
    process.stderr.write(
      'Could not find the dataset. Pass --dir <folder containing OID-rated-image-captions.v2.train.tsv>\n',
    )
    process.exit(1)
  }
  return hit
}

function runPerModel(dir: string, goodThreshold: number, goldMinRaters: number, limitImages: number | undefined): void {
  const cheapRaters = Number(arg('--k') ?? 3)
  const targets = arg('--model') ? [String(arg('--model'))] : [...MODELS]
  process.stdout.write(`\n════════ HERO on OID Rated Image Captions v2 · per-model good-caption rate ════════\n`)
  process.stdout.write(`  data: ${dir}\n`)
  process.stdout.write(`  estimand: µ = P(model's caption is truly good).  Current round scored CHEAPLY with only ${cheapRaters} raters;\n`)
  process.stdout.write(`  HERO calibrates the few-rater bias from historical full-rating gold and recovers the true rate.\n\n`)
  process.stdout.write(`  ${'model'.padEnd(9)} ${'truth'.padStart(7)} ${'naive(cheap)'.padStart(12)} │ ${'HERO-1'.padStart(7)} ${'95% CI'.padStart(17)} │ ${'HERO-2'.padStart(7)} ${'95% CI'.padStart(17)}\n`)
  for (const m of targets) {
    const inp = buildOidPerModelInputs(dir, m, { goodThreshold, goldMinRaters, limitImages, cheapRaters })
    const res = hero(inp.hist, inp.cur, 1)
    const s = inp.stats
    const ciTxt = (e: { ci: [number, number] }) => `[${pct(e.ci[0])} – ${pct(e.ci[1])}]`
    process.stdout.write(
      `  ${m.padEnd(9)} ${pct(s.truthRate).padStart(7)} ${pct(s.naiveCheapRate).padStart(12)} │ ` +
      `${pct(res.hero1.estimate).padStart(7)} ${ciTxt(res.hero1).padStart(17)} │ ` +
      `${pct(res.hero2.estimate).padStart(7)} ${ciTxt(res.hero2).padStart(17)}\n`,
    )
  }
  process.stdout.write(`\n  "truth" = full-rating good rate on current (all raters). "naive(cheap)" = the biased ${cheapRaters}-rater rate.\n`)
  process.stdout.write(`  HERO-1 de-biases the cheap rate toward truth using historical gold; HERO-2 also tightens the CI via the\n`)
  process.stdout.write(`  other-models covariate. A good result: HERO estimates land near "truth" with tight intervals.\n\n`)
}

function main(): void {
  const dir = resolveDir()
  const goodThreshold = Number(arg('--good') ?? 0.5)
  const goldMinRaters = Number(arg('--gold-raters') ?? 10)
  const limitImages = arg('--limit') ? Number(arg('--limit')) : undefined

  if (arg('--mode') === 'per-model') { runPerModel(dir, goodThreshold, goldMinRaters, limitImages); return }

  process.stdout.write(`\n════════ HERO on OID Rated Image Captions v2 ════════\n`)
  process.stdout.write(`  data: ${dir}\n`)
  process.stdout.write(`  good threshold: goodFrac ≥ ${goodThreshold} · gold needs ≥ ${goldMinRaters} raters`)
  process.stdout.write(limitImages ? ` · limit ${limitImages} images/split\n\n` : `\n\n`)

  const t0 = Date.now()
  const inp = buildOidHeroInputs(dir, { goodThreshold, goldMinRaters, limitImages })
  const res = hero(inp.hist, inp.cur, inp.numLabelers)
  const ms = Date.now() - t0

  const s = inp.stats
  process.stdout.write(`  historical (train): ${s.histImages} images, ${s.goldImages} with gold (${pct(s.goldImages / Math.max(1, s.histImages))})\n`)
  process.stdout.write(`  current (dev+test): ${s.curImages} images\n\n`)

  // ── µ̂ = E[Y], the de-noised well-captionable rate ──
  const line = (name: string, e: { estimate: number; ci: [number, number] }) =>
    `  ${name.padEnd(26)} ${pct(e.estimate).padStart(7)}   [${pct(e.ci[0])} – ${pct(e.ci[1])}]\n`
  process.stdout.write(`  ── µ̂ = E[Y]  (rate of well-captionable images) ──\n`)
  process.stdout.write(`  ${'method'.padEnd(26)} ${'estimate'.padStart(7)}   95% CI\n`)
  process.stdout.write(line('Majority vote (baseline)', res.majorityVote))
  process.stdout.write(line('HERO-1 (bias reduced)', res.hero1))
  process.stdout.write(line('HERO-2 (bias+var reduced)', res.hero2))

  // ── per-model reliability + good-caption rate ──
  process.stdout.write(`\n  ── per-model reliability (from historical gold) & good-caption rate ──\n`)
  process.stdout.write(`  ${'model'.padEnd(9)} ${'α (sens)'.padStart(9)} ${'β (spec)'.padStart(9)}   ${'naive rate'.padStart(12)} ${'95% CI'.padStart(18)}   ${'HERO-implied'.padStart(12)}\n`)
  const mu = res.hero1.estimate
  MODELS.forEach((m, j) => {
    const a = res.labelers.alpha[j], b = res.labelers.beta[j]
    const naive = s.naiveRateCurrent[j]
    const nSeen = s.perModelPairs[j]
    let naiveCol = '     —      '
    let ciCol = ''
    if (naive != null) {
      const se = Math.sqrt((naive * (1 - naive)) / Math.max(1, nSeen))
      naiveCol = pct(naive).padStart(12)
      ciCol = `[${pct(Math.max(0, naive - 1.96 * se))} – ${pct(Math.min(1, naive + 1.96 * se))}]`.padStart(18)
    }
    // HERO-implied observed-good rate: P(Z=1) = α·µ + (1−β)(1−µ)
    const implied = a * mu + (1 - b) * (1 - mu)
    process.stdout.write(`  ${m.padEnd(9)} ${num(a).padStart(9)} ${num(b).padStart(9)}   ${naiveCol} ${ciCol}   ${pct(implied).padStart(12)}\n`)
  })
  process.stdout.write(`  coverage (share of current images each model captioned): ${MODELS.map((m, j) => `${m}=${pct(s.coverage[j])}`).join('  ')}\n`)

  process.stdout.write(`\n  computed in ${ms} ms. µ̂ is the shared captionability HERO de-noises using ${inp.numLabelers} model-labelers + historical gold;\n`)
  process.stdout.write(`  α is the cleanest per-model quality signal (P(good caption | captionable image)).\n\n`)
}

main()
