/**
 * Step 1 of the eval agent: DATA CLEANING.
 *
 * Benchmark datasets arrive in many shapes (a folder of images + a CSV/JSON/JSONL
 * of annotations, or per-image caption files, or images alone). We normalize
 * whatever is in the `benchmark/` folder into one understandable schema — an
 * **image-text pair** plus empty slots for the two labels the rest of the agent
 * produces:  { id, image, text, silverLabel (AI), humanLabel, source }.
 *
 * The work is split so a HUMAN can make the judgment calls:
 *   - `analyzeBenchmark()` — deterministic detection (which column is the image,
 *     the caption, an existing label; what's missing). No decisions made.
 *   - `buildReport()` — applies a set of DECISIONS (chosen columns, what to do
 *     with images missing captions) to produce the cleaned records.
 *
 * The non-interactive CLI (`npm run clean`) just uses the detected defaults; the
 * interactive cleaning agent (`npm run clean-ui`) asks the user for the decisions.
 */

import { readFileSync, readdirSync, statSync, existsSync } from 'node:fs'
import { join, relative, extname, basename } from 'node:path'

export interface CleanRecord {
  id: string
  image: string
  text: string | null
  /** The LM/model's rating of how well the text matches the image (from the benchmark). */
  silverLabel: string | null
  /** The human's rating of how well the text matches the image (from the benchmark). */
  humanLabel: string | null
  source?: Record<string, unknown>
}

/** One candidate column and what its values look like (for offering choices). */
export interface ColumnInfo {
  key: string
  sample: string
  looksImage: boolean
  avgLen: number
}

/** Deterministic detection result — the input to a human's decisions. */
export interface BenchmarkAnalysis {
  inputDir: string
  images: string[]
  annotationFile: string | null
  columns: ColumnInfo[]
  detected: { image: string | null; text: string | null; silver: string | null; human: string | null }
  annotations: Record<string, unknown>[]
}

/** The decisions a user (or the defaults) make about how to clean. */
export interface CleanDecisions {
  imageCol: string | null
  textCol: string | null
  /** Column holding the LM/model label (→ silverLabel). */
  silverCol: string | null
  /** Column holding the human label (→ humanLabel). */
  humanCol: string | null
  /** true = drop images that have no caption; false = keep them (flagged). */
  dropMissingCaption: boolean
}

export interface CleanReport {
  inputDir: string
  images: number
  annotationFile: string | null
  decisions: CleanDecisions
  records: CleanRecord[]
  completePairs: number
  missingCaption: string[]
  unmatchedAnnotations: { ref: string; text: string | null }[]
}

const IMAGE_EXT = /\.(png|jpe?g|webp|gif|bmp|tiff?)$/i
const IMAGE_REF = /\.(png|jpe?g|webp|gif|bmp|tiff?)(\?|$)/i
const NAME_HINTS = {
  image: /(^|[_\s-])(image|img|file|filename|path|url|photo|picture)([_\s-]|$)/i,
  text: /(caption|text|sentence|description|desc|prompt|title|utterance|query|question|alt)/i,
  silver: /(silver|model|machine|\bai\b|\blm\b|auto|system|gpt|deepseek|predicted|pred)([_\s-]?(label|score|rating|judg\w*|verdict|quality|match|align\w*))?/i,
  human: /(human|annotator|manual|gold|expert|worker|crowd|rater|reference|ground.?truth)([_\s-]?(label|score|rating|judg\w*|verdict|quality|match|align\w*))?/i,
}

function walk(dir: string, root = dir, skip = ''): string[] {
  const out: string[] = []
  for (const entry of readdirSync(dir)) {
    if (entry.startsWith('.')) continue
    const full = join(dir, entry)
    if (skip && full.startsWith(skip)) continue
    const st = statSync(full)
    if (st.isDirectory()) out.push(...walk(full, root, skip))
    else out.push(relative(root, full))
  }
  return out
}

function parseDelimited(text: string, delimiter: string): Record<string, string>[] {
  const rows: string[][] = []
  let field = ''
  let row: string[] = []
  let inQuotes = false
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (inQuotes) {
      if (c === '"') { if (text[i + 1] === '"') { field += '"'; i++ } else inQuotes = false } else field += c
    } else if (c === '"') inQuotes = true
    else if (c === delimiter) { row.push(field); field = '' }
    else if (c === '\n') { row.push(field); rows.push(row); field = ''; row = [] }
    else if (c === '\r') { /* ignore */ }
    else field += c
  }
  if (field.length > 0 || row.length > 0) { row.push(field); rows.push(row) }
  if (rows.length === 0) return []
  const header = rows[0].map(h => h.trim())
  return rows.slice(1)
    .filter(r => r.some(v => v.trim().length > 0))
    .map(r => Object.fromEntries(header.map((h, i) => [h, (r[i] ?? '').trim()])))
}

export function parseAnnotations(path: string): Record<string, unknown>[] {
  const text = readFileSync(path, 'utf8')
  const ext = extname(path).toLowerCase()
  if (ext === '.jsonl' || ext === '.ndjson') {
    return text.split('\n').map(l => l.trim()).filter(Boolean).map(l => JSON.parse(l) as Record<string, unknown>)
  }
  if (ext === '.json') {
    const data = JSON.parse(text) as unknown
    const arr = Array.isArray(data) ? data : Array.isArray((data as { data?: unknown }).data) ? (data as { data: unknown[] }).data : []
    return arr.filter((x): x is Record<string, unknown> => typeof x === 'object' && x !== null)
  }
  return parseDelimited(text, ext === '.tsv' ? '\t' : ',')
}

function analyzeColumns(rows: Record<string, unknown>[]): { columns: ColumnInfo[]; detected: BenchmarkAnalysis['detected'] } {
  const keys = [...new Set(rows.flatMap(r => Object.keys(r)))]
  const sampleRows = rows.slice(0, 50)
  const strVals = (k: string) => sampleRows.map(r => r[k]).filter((v): v is string => typeof v === 'string')
  const looksImage = (k: string) => { const v = strVals(k); return v.length > 0 && v.filter(s => IMAGE_REF.test(s)).length >= v.length * 0.5 }
  const avgLen = (k: string) => { const v = strVals(k); return v.length ? v.reduce((a, s) => a + s.length, 0) / v.length : 0 }

  const columns: ColumnInfo[] = keys.map(k => ({
    key: k,
    sample: strVals(k)[0] ?? String(sampleRows[0]?.[k] ?? ''),
    looksImage: looksImage(k),
    avgLen: Math.round(avgLen(k)),
  }))
  const image = keys.find(k => NAME_HINTS.image.test(k) && looksImage(k)) ?? keys.find(k => looksImage(k)) ?? keys.find(k => NAME_HINTS.image.test(k)) ?? null
  const silver = keys.find(k => k !== image && NAME_HINTS.silver.test(k)) ?? null
  const human = keys.find(k => k !== image && k !== silver && NAME_HINTS.human.test(k)) ?? null
  const taken = new Set([image, silver, human])
  const text = keys.find(k => !taken.has(k) && NAME_HINTS.text.test(k))
    ?? keys.filter(k => !taken.has(k)).sort((a, b) => avgLen(b) - avgLen(a))[0] ?? null
  return { columns, detected: { image, text, silver, human } }
}

/** Deterministic analysis — detect the dataset's structure without deciding anything. */
export function analyzeBenchmark(inputDir: string, outputDir = join(inputDir, 'cleaned')): BenchmarkAnalysis {
  if (!existsSync(inputDir)) throw new Error(`benchmark folder not found: ${inputDir}`)
  const allFiles = walk(inputDir, inputDir, outputDir)
  const images = allFiles.filter(f => IMAGE_EXT.test(f)).sort()
  const annotationFile = allFiles.filter(f => /\.(csv|tsv|jsonl|ndjson|json)$/i.test(f)).sort((a, b) => a.length - b.length)[0] ?? null
  const annotations = annotationFile ? parseAnnotations(join(inputDir, annotationFile)) : []
  const { columns, detected } = annotations.length ? analyzeColumns(annotations) : { columns: [], detected: { image: null, text: null, silver: null, human: null } }
  return { inputDir, images, annotationFile, columns, detected, annotations }
}

/** Sensible defaults for the non-interactive path. */
export function defaultDecisions(analysis: BenchmarkAnalysis): CleanDecisions {
  const d = analysis.detected
  return { imageCol: d.image, textCol: d.text, silverCol: d.silver, humanCol: d.human, dropMissingCaption: false }
}

/** Apply a set of DECISIONS to an analysis to produce cleaned records. */
export function buildReport(analysis: BenchmarkAnalysis, decisions: CleanDecisions): CleanReport {
  const { inputDir, images, annotations } = analysis
  const cell = (raw: Record<string, unknown>, col: string | null): string | null => {
    if (!col) return null
    const v = raw[col]
    return v == null || String(v) === '' ? null : String(v)
  }
  const byRef = new Map<string, { text: string | null; silver: string | null; human: string | null; raw: Record<string, unknown> }>()
  for (const raw of annotations) {
    const ref = decisions.imageCol ? String(raw[decisions.imageCol] ?? '') : ''
    const entry = { text: cell(raw, decisions.textCol), silver: cell(raw, decisions.silverCol), human: cell(raw, decisions.humanCol), raw }
    if (ref) { byRef.set(ref, entry); byRef.set(basename(ref).toLowerCase(), entry) }
  }

  const records: CleanRecord[] = []
  const missingCaption: string[] = []
  const usedRefs = new Set<string>()
  for (const image of images) {
    const hit = byRef.get(image) ?? byRef.get(basename(image).toLowerCase())
    let text = hit?.text ?? null
    if (hit) { usedRefs.add(image); usedRefs.add(basename(image).toLowerCase()) }
    if (text == null) {
      const sidecar = join(inputDir, image.replace(IMAGE_EXT, '.txt'))
      if (existsSync(sidecar)) text = readFileSync(sidecar, 'utf8').trim()
    }
    const hasText = text != null && text.length > 0
    if (!hasText) {
      missingCaption.push(image)
      if (decisions.dropMissingCaption) continue // user chose to drop uncaptioned images
    }
    records.push({
      id: image, image, text: hasText ? text : null,
      silverLabel: hit?.silver ?? null,
      humanLabel: hit?.human ?? null,
      ...(hit ? { source: { ...hit.raw } } : {}),
    })
  }

  const unmatchedAnnotations: { ref: string; text: string | null }[] = []
  if (decisions.imageCol) {
    for (const raw of annotations) {
      const ref = String(raw[decisions.imageCol] ?? '')
      if (ref && !usedRefs.has(ref) && !usedRefs.has(basename(ref).toLowerCase())) {
        unmatchedAnnotations.push({ ref, text: decisions.textCol ? String(raw[decisions.textCol] ?? '') : null })
      }
    }
  }

  return {
    inputDir, images: images.length, annotationFile: analysis.annotationFile,
    decisions, records, completePairs: records.filter(r => r.text != null).length,
    missingCaption, unmatchedAnnotations,
  }
}

/** Non-interactive one-shot: analyze + apply detected defaults. */
export function cleanBenchmark(inputDir: string, outputDir: string): CleanReport {
  const analysis = analyzeBenchmark(inputDir, outputDir)
  return buildReport(analysis, defaultDecisions(analysis))
}

export function renderSummary(report: CleanReport): string {
  const d = report.decisions
  const sample = report.records.slice(0, 3)
  const lines: string[] = []
  lines.push('# Benchmark cleaning summary', '')
  lines.push(`- **Input folder:** \`${report.inputDir}\``)
  lines.push(`- **Generated:** ${new Date().toISOString()}`, '')
  lines.push('## Decisions used', '')
  lines.push(`- image column: ${d.imageCol ? `\`${d.imageCol}\`` : '—'}`)
  lines.push(`- text (caption) column: ${d.textCol ? `\`${d.textCol}\`` : '—'}`)
  lines.push(`- silver (model) label column → \`silverLabel\`: ${d.silverCol ? `\`${d.silverCol}\`` : '—'}`)
  lines.push(`- human label column → \`humanLabel\`: ${d.humanCol ? `\`${d.humanCol}\`` : '—'}`)
  lines.push(`- images missing a caption: ${d.dropMissingCaption ? '**dropped**' : '**kept & flagged**'}`, '')
  lines.push('## Result', '')
  lines.push(`- Images on disk: **${report.images}**`)
  lines.push(`- Annotation file: ${report.annotationFile ? `\`${report.annotationFile}\`` : '_none_'}`)
  lines.push(`- Records written: **${report.records.length}**`)
  lines.push(`- Complete image-text pairs: **${report.completePairs}**`)
  lines.push(`- ⚠️ Images missing a caption: **${report.missingCaption.length}**`)
  lines.push(`- ⚠️ Annotation rows with no matching image: **${report.unmatchedAnnotations.length}**`, '')
  lines.push('## Schema (`dataset.jsonl` / `dataset.csv`)', '')
  lines.push('| field | meaning |', '|---|---|')
  lines.push('| `id` / `image` | image path, relative to the benchmark folder |')
  lines.push('| `text` | the caption paired with the image (the image-text pair) |')
  lines.push('| `silverLabel` | the **model/LM label** from the benchmark — how well it judged the text-image match |')
  lines.push('| `humanLabel` | the **human label** from the benchmark — the human judgment of the match |')
  lines.push('| `source` | the full original annotation row, kept for traceability |', '')
  if (sample.length) {
    lines.push('## Sample records', '', '```json')
    for (const r of sample) lines.push(JSON.stringify(r))
    lines.push('```', '')
  }
  if (report.missingCaption.length) {
    lines.push('## ⚠️ Images missing captions', '')
    for (const m of report.missingCaption.slice(0, 20)) lines.push(`- \`${m}\``)
    lines.push('')
  }
  if (report.unmatchedAnnotations.length) {
    lines.push('## ⚠️ Annotation rows with no matching image', '')
    for (const u of report.unmatchedAnnotations.slice(0, 20)) lines.push(`- \`${u.ref}\`${u.text ? ` — "${u.text}"` : ''}`)
    lines.push('')
  }
  return lines.join('\n')
}

function csvCell(v: unknown): string {
  const s = v == null ? '' : String(v)
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
}

export function renderCsv(records: CleanRecord[]): string {
  const head = ['id', 'image', 'text', 'silverLabel', 'humanLabel']
  const rows = records.map(r => [r.id, r.image, r.text, r.silverLabel, r.humanLabel].map(csvCell).join(','))
  return [head.join(','), ...rows].join('\n') + '\n'
}
