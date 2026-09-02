/**
 * Proves the labeler-ID-aware adapter builds a true MULTI-labeler HERO input and that hero()
 * recovers each labeler's (α, β) — the capability the OID demo (no labeler ids) cannot exercise.
 *
 *   npm run test:table
 */

import process from 'node:process'
import assert from 'node:assert'
import { buildHeroFromRows, type LabelerColumns } from '../src/labeler-adapter.ts'
import { hero } from '../src/hero.ts'
import { makeRng } from '../src/hero-sim.ts'

type Row = Record<string, unknown>

// Ground truth: µ = P(Y=1); 3 labelers with distinct reliabilities.
const MU = 0.42
const ALPHA = [0.95, 0.80, 0.70]   // sensitivity P(Z=1|Y=1)
const BETA  = [0.90, 0.85, 0.65]   // specificity P(Z=0|Y=0)

function genRows(n: number, round: string, withGold: boolean, rng: () => number): Row[] {
  const rows: Row[] = []
  for (let i = 0; i < n; i++) {
    const y = rng() < MU ? 1 : 0
    const item = `${round}_${i}`
    for (let j = 0; j < ALPHA.length; j++) {
      const p = y === 1 ? ALPHA[j] : 1 - BETA[j]     // P(Z=1)
      const z = rng() < p ? 1 : 0
      rows.push({ item, labeler: `L${j}`, silver: z, gold: withGold ? y : '', round, x: y + rng() * 0.2 })
    }
  }
  return rows
}

function main(): void {
  const rng = makeRng(7)
  const cols: LabelerColumns = { item: 'item', labeler: 'labeler', silver: 'silver', gold: 'gold', round: 'round', x: 'x' }
  // Large historical set WITH gold (anchors calibration) + current set WITHOUT gold.
  const rows = [...genRows(4000, 'historical', true, rng), ...genRows(600, 'current', false, rng)]

  const built = buildHeroFromRows(rows, cols)
  assert.strictEqual(built.numLabelers, 3, 'should detect 3 labelers')
  assert.strictEqual(built.hist.silver[0].length, 3, 'silver matrix should have one column per labeler')
  assert.ok(built.stats.goldItems > 3000, 'historical gold should be present')

  const res = hero(built.hist, built.cur, built.numLabelers)

  // Per-labeler reliabilities recovered within tolerance.
  let maxErr = 0
  for (let j = 0; j < 3; j++) {
    maxErr = Math.max(maxErr, Math.abs(res.labelers.alpha[j] - ALPHA[j]), Math.abs(res.labelers.beta[j] - BETA[j]))
  }
  const muErr = Math.abs(res.hero1.estimate - MU)

  process.stdout.write(`labelers=${built.numLabelers}  µ̂(HERO-1)=${res.hero1.estimate.toFixed(3)} (truth ${MU})  |bias|=${muErr.toFixed(3)}\n`)
  built.labelers.forEach((l, j) => process.stdout.write(`  ${l}: α̂=${res.labelers.alpha[j].toFixed(2)} (truth ${ALPHA[j]})  β̂=${res.labelers.beta[j].toFixed(2)} (truth ${BETA[j]})\n`))
  process.stdout.write(`  max per-labeler reliability error=${maxErr.toFixed(3)}\n`)

  assert.ok(muErr < 0.03, `HERO-1 should recover µ (|bias| ${muErr.toFixed(3)} < 0.03)`)
  assert.ok(maxErr < 0.06, `per-labeler α/β should be recovered (max err ${maxErr.toFixed(3)} < 0.06)`)
  process.stdout.write('\n✅ labeler-adapter: multi-labeler input built and reliabilities recovered.\n')
}

main()
