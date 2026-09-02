/**
 * CLI for step 1 — data cleaning.
 *
 *   npm run clean                         # cleans ./benchmark → ./benchmark/cleaned
 *   npm run clean -- --in path --out path
 *
 * Writes three files into the output folder:
 *   - dataset.jsonl   the normalized records (one image-text pair per line)
 *   - dataset.csv     a flat view you can open in a spreadsheet
 *   - summary.md      a human-readable report of what was found + any warnings
 */

import { mkdirSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import process from 'node:process'
import { cleanBenchmark, renderSummary, renderCsv } from './clean.ts'

function arg(name: string, fallback: string): string {
  const i = process.argv.indexOf(name)
  return i !== -1 && process.argv[i + 1] ? process.argv[i + 1] : fallback
}

function main(): void {
  const inputDir = resolve(arg('--in', 'benchmark'))
  const outputDir = resolve(arg('--out', join(arg('--in', 'benchmark'), 'cleaned')))

  const report = cleanBenchmark(inputDir, outputDir)

  mkdirSync(outputDir, { recursive: true })
  writeFileSync(join(outputDir, 'dataset.jsonl'), report.records.map(r => JSON.stringify(r)).join('\n') + '\n')
  writeFileSync(join(outputDir, 'dataset.csv'), renderCsv(report.records))
  writeFileSync(join(outputDir, 'summary.md'), renderSummary(report))

  const d = report.decisions
  process.stdout.write('\n──────── benchmark cleaned ────────\n')
  process.stdout.write(`  images found:        ${report.images}\n`)
  process.stdout.write(`  annotation file:     ${report.annotationFile ?? '(none)'}\n`)
  process.stdout.write(`  columns used:        image=${d.imageCol ?? '—'}  text=${d.textCol ?? '—'}  silver=${d.silverCol ?? '—'}  human=${d.humanCol ?? '—'}\n`)
  process.stdout.write(`  image-text pairs:    ${report.completePairs}/${report.records.length}\n`)
  if (report.missingCaption.length) process.stdout.write(`  ⚠ missing captions:  ${report.missingCaption.length}\n`)
  if (report.unmatchedAnnotations.length) process.stdout.write(`  ⚠ unmatched rows:    ${report.unmatchedAnnotations.length}\n`)
  process.stdout.write(`\n  wrote → ${join(outputDir, 'dataset.jsonl')}\n`)
  process.stdout.write(`         ${join(outputDir, 'dataset.csv')}\n`)
  process.stdout.write(`         ${join(outputDir, 'summary.md')}\n\n`)
}

main()
