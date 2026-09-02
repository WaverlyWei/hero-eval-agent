/**
 * Dataset INSPECTION for the data-preparation agent.
 *
 * The user roughly knows "this is some benchmark data" and drops in a folder (or
 * a .zip). This module looks inside — WITHOUT deciding anything — and produces a
 * structured inventory + findings the agent can turn into a plain-language report:
 *   - What files are here? (images, annotation files + their columns, READMEs)
 *   - Are there image-text pairs? silver (machine) labels? gold (human) labels?
 *
 * Deterministic; the AGENT does the interpreting/reporting on top of this.
 */

import { readFileSync, readdirSync, statSync, existsSync, mkdirSync } from 'node:fs'
import { join, relative, extname, basename } from 'node:path'
import AdmZip from 'adm-zip'

const IMAGE_EXT = /\.(png|jpe?g|webp|gif|bmp|tiff?)$/i
const DATA_EXT = /\.(csv|tsv|jsonl|ndjson|json|parquet)$/i
const DOC_RE = /(^|\/)(readme|read_me|license|about|dataset[-_ ]?card|data[-_ ]?dictionary|schema)\b|\.(md|txt|rst)$/i

// Filename signals for the four things the user cares about.
const SIG = {
  silver: /(machine[-_ ]?(generated|image)?[-_ ]?labels?|silver|(^|[-_])(lm|model|ai|gpt|auto|system)[-_].*(label|score))/i,
  gold: /(human[-_ ]?(verified|image)?[-_ ]?labels?|(^|[-_])human[-_]|\bgold\b|annotator|expert|verified|ground[-_ ]?truth)/i,
  imageText: /(narrative|caption|image[-_ ]?text|alt[-_ ]?text|\bsentences?\b)/i,
}
const COL = {
  image: /(^|[_\s-])(image|img|imageid|file|filename|path|url)([_\s-]|$)/i,
  text: /(caption|text|sentence|description|narrative|prompt|title)/i,
  silver: /(silver|model|machine|\bai\b|\blm\b|gpt|predicted|confidence)/i,
  gold: /(human|gold|annotator|verified|expert|ground.?truth)/i,
  // Human judgments are often stored as rating aggregates rather than a labeled column.
  rating: /(rating|ratings|user.?rating|good.?ratings?|count.?ratings?|avg.?rating|rounded.?avg)/i,
}

export interface DataFileInfo {
  path: string
  kind: 'csv' | 'tsv' | 'json' | 'jsonl' | 'parquet' | 'other'
  columns: string[]
  rowsPreview: number
}
export interface DocInfo { path: string; excerpt: string }
export interface Findings {
  hasImages: boolean
  hasImageText: boolean
  hasSilverLabels: boolean
  hasGoldLabels: boolean
  notes: string[]
}
export interface DatasetInventory {
  root: string
  totalFiles: number
  images: { count: number; formats: string[] }
  dataFiles: DataFileInfo[]
  docs: DocInfo[]
  findings: Findings
}

/** Extract a .zip into destDir (created if needed); returns destDir. */
export function unzipTo(zipPath: string, destDir: string): string {
  mkdirSync(destDir, { recursive: true })
  new AdmZip(zipPath).extractAllTo(destDir, true)
  return destDir
}

function walk(dir: string, root = dir): string[] {
  const out: string[] = []
  for (const entry of readdirSync(dir)) {
    if (entry.startsWith('.') || entry === '__MACOSX' || entry === 'node_modules' || entry === 'cleaned') continue
    const full = join(dir, entry)
    let st
    try { st = statSync(full) } catch { continue }
    if (st.isDirectory()) out.push(...walk(full, root))
    else out.push(relative(root, full))
  }
  return out
}

/** Peek the column/field names of a tabular/JSON file without fully loading it. */
function peekColumns(path: string): { columns: string[]; rows: number } {
  const ext = extname(path).toLowerCase()
  let text = ''
  try { text = readFileSync(path, 'utf8') } catch { return { columns: [], rows: 0 } }
  if (ext === '.jsonl' || ext === '.ndjson') {
    const lines = text.split('\n').map(l => l.trim()).filter(Boolean)
    try { return { columns: Object.keys(JSON.parse(lines[0]) as object), rows: lines.length } } catch { return { columns: [], rows: lines.length } }
  }
  if (ext === '.json') {
    try {
      const data = JSON.parse(text) as unknown
      const arr = Array.isArray(data) ? data : Array.isArray((data as { data?: unknown }).data) ? (data as { data: unknown[] }).data : []
      const first = arr[0]
      return { columns: first && typeof first === 'object' ? Object.keys(first as object) : [], rows: arr.length }
    } catch { return { columns: [], rows: 0 } }
  }
  const delim = ext === '.tsv' ? '\t' : ','
  const lines = text.split('\n').filter(l => l.trim().length)
  const columns = (lines[0] ?? '').split(delim).map(h => h.trim().replace(/^"|"$/g, ''))
  return { columns, rows: Math.max(0, lines.length - 1) }
}

function kindOf(path: string): DataFileInfo['kind'] {
  const e = extname(path).toLowerCase()
  return e === '.csv' ? 'csv' : e === '.tsv' ? 'tsv' : e === '.jsonl' || e === '.ndjson' ? 'jsonl' : e === '.json' ? 'json' : e === '.parquet' ? 'parquet' : 'other'
}

/** Inspect a dataset folder and produce an inventory + findings. */
export function inspectDataset(root: string): DatasetInventory {
  if (!existsSync(root)) throw new Error(`dataset folder not found: ${root}`)
  const files = walk(root)
  const imageFiles = files.filter(f => IMAGE_EXT.test(f))
  const formats = [...new Set(imageFiles.map(f => extname(f).toLowerCase().replace('.', '')))]

  const dataFiles: DataFileInfo[] = files.filter(f => DATA_EXT.test(f)).map((f) => {
    const { columns, rows } = peekColumns(join(root, f))
    return { path: f, kind: kindOf(f), columns, rowsPreview: rows }
  })
  const docs: DocInfo[] = files.filter(f => DOC_RE.test(f) && !DATA_EXT.test(f)).map(f => ({
    path: f,
    excerpt: (() => { try { return readFileSync(join(root, f), 'utf8').slice(0, 4000) } catch { return '' } })(),
  }))

  const anyFile = (re: RegExp) => dataFiles.some(d => re.test(d.path))
  const anyCol = (re: RegExp) => dataFiles.some(d => d.columns.some(c => re.test(c)))
  const hasImages = imageFiles.length > 0 || anyCol(/imageid|image_?url|image_?path|filename/i)
  const hasImageText = anyFile(SIG.imageText) || anyCol(COL.text)
  const hasSilverLabels = anyFile(SIG.silver) || anyCol(COL.silver)
  const hasGoldLabels = anyFile(SIG.gold) || anyCol(COL.gold) || anyCol(COL.rating)

  const notes: string[] = []
  const named = (re: RegExp, what: string) => { const m = dataFiles.filter(d => re.test(d.path)).map(d => d.path); if (m.length) notes.push(`${what}: ${m.slice(0, 3).join(', ')}${m.length > 3 ? ` (+${m.length - 3})` : ''}`) }
  named(SIG.silver, 'silver/machine label file(s)')
  named(SIG.gold, 'human/gold label file(s)')
  named(SIG.imageText, 'image-text (captions/narratives) file(s)')
  const ratingCols = [...new Set(dataFiles.flatMap(d => d.columns.filter(c => COL.rating.test(c))))]
  if (ratingCols.length && !anyFile(SIG.gold) && !anyCol(COL.gold)) {
    notes.push(`human ratings stored as aggregate columns (the gold label may need to be derived): ${ratingCols.slice(0, 4).join(', ')}`)
  }
  if (docs.length) notes.push(`documentation: ${docs.map(d => d.path).join(', ')}`)
  if (imageFiles.length) notes.push(`${imageFiles.length} image file(s) on disk (${formats.join(', ')})`)

  return {
    root, totalFiles: files.length,
    images: { count: imageFiles.length, formats },
    dataFiles, docs,
    findings: { hasImages, hasImageText, hasSilverLabels, hasGoldLabels, notes },
  }
}

/** A compact summary string an agent can hand back to the model as a tool result. */
export function inventorySummary(inv: DatasetInventory): Record<string, unknown> {
  return {
    total_files: inv.totalFiles,
    images: inv.images.count,
    image_formats: inv.images.formats,
    data_files: inv.dataFiles.map(d => ({ path: d.path, kind: d.kind, columns: d.columns, rows: d.rowsPreview })),
    docs: inv.docs.map(d => d.path),
    findings: {
      has_images: inv.findings.hasImages,
      has_image_text_pairs: inv.findings.hasImageText,
      has_silver_labels: inv.findings.hasSilverLabels,
      has_gold_labels: inv.findings.hasGoldLabels,
      notes: inv.findings.notes,
    },
  }
}
