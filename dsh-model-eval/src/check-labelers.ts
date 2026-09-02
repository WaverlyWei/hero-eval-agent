/**
 * Check whether an image-labels file has MULTIPLE labelers per image — the key
 * fact for whether HERO's per-labeler calibration applies. Point it at an
 * Open-Images-style CSV (ImageID, Source, LabelName, Confidence) or any table
 * with an image-id column and a labeler/source column.
 *
 *   npm run check -- <file.csv> [--image ImageID] [--labeler Source]
 *
 * Reports: distinct sources/labelers, how many labels each image has, and — for
 * a fixed target — how many DISTINCT labelers gave a judgment on the same image
 * (that count > 1 is what HERO needs).
 */

import process from 'node:process'
import { existsSync } from 'node:fs'
import { resolve } from 'node:path'
import { parseAnnotations } from './clean.ts'

function arg(name: string): string | undefined {
  const i = process.argv.indexOf(name)
  return i !== -1 ? process.argv[i + 1] : undefined
}
const pick = (cols: string[], re: RegExp) => cols.find(c => re.test(c))

function main(): void {
  const file = process.argv[2] && !process.argv[2].startsWith('--') ? process.argv[2] : arg('--file')
  if (!file) { process.stdout.write('Usage: npm run check -- <image-labels.csv> [--image <col>] [--labeler <col>]\n'); process.exitCode = 1; return }
  const path = resolve(file)
  if (!existsSync(path)) { process.stderr.write(`file not found: ${path}\n`); process.exitCode = 1; return }

  const rows = parseAnnotations(path)
  if (!rows.length) { process.stderr.write('no rows parsed\n'); process.exitCode = 1; return }
  const cols = [...new Set(rows.flatMap(r => Object.keys(r)))]
  const imageCol = arg('--image') ?? pick(cols, /(^|[_\s])(imageid|image_?id|image|img|filename|item)([_\s]|$)/i) ?? cols[0]
  const labelerCol = arg('--labeler') ?? pick(cols, /(source|labeler|annotator|rater|worker|model|judge|system)/i)
  const targetCol = pick(cols, /(labelname|label|class|target|category)/i)

  process.stdout.write(`\n──────── labeler check: ${file} ────────\n`)
  process.stdout.write(`  rows: ${rows.length} · columns: ${cols.join(', ')}\n`)
  process.stdout.write(`  detected → image=${imageCol}  labeler=${labelerCol ?? '(none found)'}  target=${targetCol ?? '(none)'}\n\n`)

  // rows per image
  const perImage = new Map<string, number>()
  for (const r of rows) { const k = String(r[imageCol] ?? ''); perImage.set(k, (perImage.get(k) ?? 0) + 1) }
  const counts = [...perImage.values()]
  const withMulti = counts.filter(c => c > 1).length
  process.stdout.write(`  distinct images: ${perImage.size}\n`)
  process.stdout.write(`  rows per image: max ${Math.max(...counts)}, avg ${(counts.reduce((a, b) => a + b, 0) / counts.length).toFixed(2)}, images with >1 row: ${withMulti} (${(withMulti / perImage.size * 100).toFixed(0)}%)\n`)

  if (labelerCol) {
    const labelers = new Set(rows.map(r => String(r[labelerCol] ?? '')))
    process.stdout.write(`\n  distinct labelers/sources (${labelerCol}): ${labelers.size}\n`)
    process.stdout.write(`    ${[...labelers].slice(0, 12).join(', ')}${labelers.size > 12 ? ' …' : ''}\n`)
    // distinct labelers per image (overall)
    const labelersPerImage = new Map<string, Set<string>>()
    for (const r of rows) { const k = String(r[imageCol] ?? ''); (labelersPerImage.get(k) ?? labelersPerImage.set(k, new Set()).get(k)!).add(String(r[labelerCol] ?? '')) }
    const multiLabeler = [...labelersPerImage.values()].filter(s => s.size > 1).length
    process.stdout.write(`  images with >1 distinct labeler: ${multiLabeler} (${(multiLabeler / perImage.size * 100).toFixed(0)}%)\n`)

    // The HERO-relevant count: distinct labelers on the SAME (image, target).
    if (targetCol) {
      const perImageTarget = new Map<string, Set<string>>()
      for (const r of rows) {
        const k = `${String(r[imageCol] ?? '')}||${String(r[targetCol] ?? '')}`
        ;(perImageTarget.get(k) ?? perImageTarget.set(k, new Set()).get(k)!).add(String(r[labelerCol] ?? ''))
      }
      const sizes = [...perImageTarget.values()].map(s => s.size)
      const multi = sizes.filter(s => s > 1).length
      process.stdout.write(`\n  ► HERO check — distinct labelers on the SAME (image, ${targetCol}):\n`)
      process.stdout.write(`    max ${Math.max(...sizes)} labelers; (image,target) pairs with >1 labeler: ${multi} (${(multi / sizes.length * 100).toFixed(0)}%)\n`)
      process.stdout.write(multi > 0
        ? `    ✅ multiple labelers per item exist — HERO's per-labeler calibration applies.\n`
        : `    ⚠ only one labeler per item here — HERO needs multiple silver labelers on the same target.\n`)
    }
  } else {
    process.stdout.write(`\n  ⚠ no labeler/source column detected — pass --labeler <col> to check for multiple labelers.\n`)
  }
  process.stdout.write('\n')
}

main()
