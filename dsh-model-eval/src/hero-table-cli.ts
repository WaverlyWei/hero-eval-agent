/**
 * Run HERO on a REAL-WORLD long table that carries labeler IDs (unlike OID).
 *
 *   npm run hero:table -- <file.csv|tsv|jsonl> [--item ID] [--labeler ID] [--silver COL]
 *                                              [--gold COL] [--round COL] [--x COL]
 *
 * Columns are auto-detected; override any with the flags. Prints µ̂ + 95% CI and each
 * labeler's calibrated sensitivity α / specificity β (the per-labeler reliabilities OID can't give).
 */

import process from 'node:process'
import { existsSync } from 'node:fs'
import { buildHeroFromTable } from './labeler-adapter.ts'
import { hero, type Estimate } from './hero.ts'

const arg = (n: string) => { const i = process.argv.indexOf(n); return i !== -1 ? process.argv[i + 1] : undefined }
const pct = (e: Estimate) => `${(e.estimate * 100).toFixed(1)}% (95% CI ${(e.ci[0] * 100).toFixed(1)}–${(e.ci[1] * 100).toFixed(1)}%)`

function main(): void {
  const file = process.argv[2] && !process.argv[2].startsWith('--') ? process.argv[2] : arg('--file')
  if (!file || !existsSync(file)) { process.stderr.write('Usage: npm run hero:table -- <long-table.csv> [--item .. --labeler .. --silver .. --gold .. --round .. --x ..]\n'); process.exit(1) }

  const built = buildHeroFromTable(file, {
    item: arg('--item'), labeler: arg('--labeler'), silver: arg('--silver'),
    gold: arg('--gold'), round: arg('--round'), x: arg('--x'),
  })
  const res = hero(built.hist, built.cur, built.numLabelers)

  process.stdout.write(`\n──────── HERO on ${file} ────────\n`)
  process.stdout.write(`  columns → item=${built.cols.item} labeler=${built.cols.labeler} silver=${built.cols.silver} gold=${built.cols.gold ?? '(none)'} round=${built.cols.round ?? '(none)'} x=${built.cols.x ?? '(none)'}\n`)
  process.stdout.write(`  labelers: ${built.numLabelers} · historical items: ${built.stats.histItems} (${built.stats.goldItems} with gold) · current items: ${built.stats.curItems}\n`)
  process.stdout.write(`  labels/item — historical ${built.stats.labelsPerItemHist.toFixed(1)}, current ${built.stats.labelsPerItemCur.toFixed(1)}\n\n`)
  process.stdout.write(`  µ̂  majority vote : ${pct(res.majorityVote)}\n`)
  process.stdout.write(`  µ̂  HERO-1        : ${pct(res.hero1)}\n`)
  process.stdout.write(`  µ̂  HERO-2        : ${pct(res.hero2)}\n\n`)
  process.stdout.write(`  per-labeler reliability (calibrated from historical gold):\n`)
  built.labelers.forEach((l, j) => process.stdout.write(`    ${l.padEnd(16)} α=${res.labelers.alpha[j].toFixed(3)}  β=${res.labelers.beta[j].toFixed(3)}\n`))
  process.stdout.write('\n')
}

main()
