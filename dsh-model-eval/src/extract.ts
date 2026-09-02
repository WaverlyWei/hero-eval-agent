/**
 * Multi-file EXTRACTION for the data-preparation agent.
 *
 * Real benchmarks (e.g. Open Images) spread the pieces across files joined by an
 * ImageID: image-text captions in one file, silver (machine) labels in another,
 * gold (human) labels in a third, and a class-descriptions map (MID → name). This
 * module proposes a join PLAN from the inventory, then joins everything into the
 * one normalized schema (image, text, silverLabel, humanLabel). It also handles
 * the single-file case (all columns in one CSV) as a plan where every source is
 * the same file.
 */

import { readdirSync, statSync } from 'node:fs'
import { join, relative, extname, basename } from 'node:path'
import { parseAnnotations, type CleanRecord } from './clean.ts'
import type { DatasetInventory, DataFileInfo } from './inspect.ts'

const IMAGE_EXT = /\.(png|jpe?g|webp|gif|bmp|tiff?)$/i
const KEY_RE = /(image[_\s-]?id|^id$|image[_\s-]?(name|file|url|path)|filename)/i
const TEXT_RE = /(caption|narrative|sentence|text|description|prompt|title)/i
const LABEL_RE = /(label|score|rating|class|verdict|match|value)/i
const CONF_RE = /(confidence|score|prob)/i

export interface LabelSource { file: string; keyCol: string; labelCol: string; confidenceCol?: string }
/** Human ratings stored as aggregates (e.g. COUNT_RATINGS, COUNT_GOOD_RATINGS, ROUNDED_AVG_USER_RATING). */
export interface HumanRating { file: string; keyCol: string; avgCol?: string; goodCol?: string; totalCol?: string }
export interface ExtractionPlan {
  imageText: { file: string; keyCol: string; textCol: string }
  silver?: LabelSource
  human?: LabelSource
  /** Present when the human/gold label must be DERIVED from rating aggregates. */
  humanRating?: HumanRating
  classMap?: { file: string; keyCol: string; nameCol: string }
}

/** One choice the agent should ask the user before extracting (with suggestions). */
export interface Clarification { id: string; question: string; options: { label: string; description?: string }[] }
export interface ProposedPlan { plan: ExtractionPlan; clarifications: Clarification[] }
/** The user's answers to clarifications, applied during the join. */
export interface ExtractDecisions { goldDerivation?: string }

const RATING = {
  avg: /(rounded.?avg.?user.?rating|avg.?rating|average.?rating|mean.?rating|user.?rating|avg.?user)/i,
  good: /(good.?ratings?|count.?good|num.?good|n.?good)/i,
  total: /(count.?ratings?|num.?ratings?|total.?ratings?|n.?ratings?|num.?raters)/i,
}
function ratingCols(cols: string[], exclude: (string | null)[] = []): { avgCol?: string; goodCol?: string; totalCol?: string } {
  const p = (re: RegExp) => cols.find(c => re.test(c) && !exclude.includes(c)) ?? undefined
  return { avgCol: p(RATING.avg), goodCol: p(RATING.good), totalCol: p(RATING.total) }
}

const pick = (cols: string[], re: RegExp, exclude: (string | null | undefined)[] = []) =>
  cols.find(c => re.test(c) && !exclude.includes(c)) ?? null

/** Pick a key column, preferring an ImageID-style column. */
function keyCol(d: DataFileInfo): string | null {
  return pick(d.columns, KEY_RE) ?? d.columns[0] ?? null
}

/** Propose how to join this dataset into image-text pairs + silver/human labels. */
export function proposeExtractionPlan(inv: DatasetInventory): ProposedPlan | null {
  const df = inv.dataFiles
  const byPath = (re: RegExp) => df.filter(d => re.test(d.path))
  const captionFile =
    byPath(/narrative|caption/i).find(d => pick(d.columns, TEXT_RE)) ??
    df.find(d => pick(d.columns, TEXT_RE) && (pick(d.columns, KEY_RE) || pick(d.columns, /image/i)))
  if (!captionFile) return null
  const ctKey = keyCol(captionFile)
  const ctText = pick(captionFile.columns, TEXT_RE, [ctKey])
  if (!ctKey || !ctText) return null

  const silverFile = byPath(/machine.*label|silver|model|auto/i)[0]
  const humanFile = byPath(/human.*label|\bgold\b|verified|annotator/i)[0]

  const asLabelSource = (d: DataFileInfo | undefined, sameFileTextCol?: string): LabelSource | undefined => {
    if (!d) return undefined
    const k = keyCol(d)
    const label = pick(d.columns, /labelname|display|^label$/i, [k]) ?? pick(d.columns, LABEL_RE, [k, sameFileTextCol])
    if (!k || !label) return undefined
    const conf = pick(d.columns, CONF_RE, [k, label])
    return { file: d.path, keyCol: k, labelCol: label, ...(conf ? { confidenceCol: conf } : {}) }
  }

  // Single-file dataset: silver/human are columns in the caption file itself.
  let silver = asLabelSource(silverFile)
  let human = asLabelSource(humanFile)
  if (!silver) { const c = pick(captionFile.columns, /silver|model|machine|\bai\b|\blm\b|gpt|predicted/i, [ctKey, ctText]); if (c) silver = { file: captionFile.path, keyCol: ctKey, labelCol: c } }
  if (!human) { const c = pick(captionFile.columns, /human|gold|annotator|verified|expert/i, [ctKey, ctText]); if (c) human = { file: captionFile.path, keyCol: ctKey, labelCol: c } }

  // No clean human-label column? Look for human RATING aggregates (e.g. Open-Images-style
  // caption-quality data: COUNT_RATINGS / COUNT_GOOD_RATINGS / ROUNDED_AVG_USER_RATING).
  let humanRating: HumanRating | undefined
  if (!human) {
    const ratingHost = humanFile ?? captionFile
    const rc = ratingCols(ratingHost.columns, [keyCol(ratingHost), ctText])
    if (rc.avgCol || (rc.goodCol && rc.totalCol)) {
      humanRating = { file: ratingHost.path, keyCol: keyCol(ratingHost) ?? ctKey, ...rc }
    }
  }

  const classDesc = byPath(/class.?descriptions?/i)[0]
  let classMap: ExtractionPlan['classMap']
  if (classDesc) {
    const cmKey = pick(classDesc.columns, /labelname|^mid$|^id$|^label$/i) ?? classDesc.columns[0]
    const cmName = pick(classDesc.columns, /display|name|description/i, [cmKey]) ?? classDesc.columns.find(c => c !== cmKey) ?? cmKey
    if (cmKey && cmName) classMap = { file: classDesc.path, keyCol: cmKey, nameCol: cmName }
  }

  const plan: ExtractionPlan = { imageText: { file: captionFile.path, keyCol: ctKey, textCol: ctText }, silver, human, ...(humanRating ? { humanRating } : {}), ...(classMap ? { classMap } : {}) }

  // If the gold label must be DERIVED from ratings, ask the user how — with suggestions.
  const clarifications: Clarification[] = []
  if (humanRating) {
    const opts: Clarification['options'] = []
    if (humanRating.avgCol) opts.push({ label: 'average score', description: `Use \`${humanRating.avgCol}\` directly (a 0–1 average of the human ratings).` })
    if (humanRating.avgCol) opts.push({ label: 'good / not-good', description: `Label "good" when \`${humanRating.avgCol}\` ≥ 0.5, otherwise "not-good" (a clean binary gold label).` })
    if (humanRating.goodCol && humanRating.totalCol) opts.push({ label: 'fraction good', description: `\`${humanRating.goodCol}\` ÷ \`${humanRating.totalCol}\` — the share of raters who said "good".` })
    opts.push({ label: 'leave blank', description: 'Do not set a human label for now.' })
    clarifications.push({
      id: 'goldDerivation',
      question: 'This dataset stores the human (gold) judgment as rating aggregates rather than a single label. How should I turn those ratings into the human label?',
      options: opts,
    })
  }

  return { plan, clarifications }
}

/** Human-readable one-line-per-source description of a plan. */
export function describePlan(plan: ExtractionPlan): string[] {
  const lines = [`image-text: \`${plan.imageText.file}\` (key \`${plan.imageText.keyCol}\`, caption \`${plan.imageText.textCol}\`)`]
  if (plan.silver) lines.push(`silver label: \`${plan.silver.file}\` (key \`${plan.silver.keyCol}\`, label \`${plan.silver.labelCol}\`)`)
  if (plan.human) lines.push(`human label: \`${plan.human.file}\` (key \`${plan.human.keyCol}\`, label \`${plan.human.labelCol}\`)`)
  else if (plan.humanRating) lines.push(`human label: DERIVED from rating columns in \`${plan.humanRating.file}\` (${[plan.humanRating.avgCol, plan.humanRating.goodCol, plan.humanRating.totalCol].filter(Boolean).join(', ')}) — needs your choice`)
  if (plan.classMap) lines.push(`class names: \`${plan.classMap.file}\` (\`${plan.classMap.keyCol}\`→\`${plan.classMap.nameCol}\`)`)
  return lines
}

function walkImages(root: string, dir = root): string[] {
  const out: string[] = []
  for (const e of readdirSync(dir)) {
    if (e.startsWith('.') || e === '__MACOSX') continue
    const full = join(dir, e)
    let st; try { st = statSync(full) } catch { continue }
    if (st.isDirectory()) out.push(...walkImages(root, full))
    else if (IMAGE_EXT.test(e)) out.push(relative(root, full))
  }
  return out
}

/** Build key → best label map from a label file (highest confidence, else first). */
function labelMap(root: string, src: LabelSource, names: Map<string, string>): Map<string, string> {
  const map = new Map<string, string>()
  const best = new Map<string, number>()
  for (const row of parseAnnotations(join(root, src.file))) {
    const key = String(row[src.keyCol] ?? '')
    if (!key) continue
    const raw = row[src.labelCol]
    if (raw == null || String(raw) === '') continue
    const label = names.get(String(raw)) ?? String(raw)
    const conf = src.confidenceCol ? Number(row[src.confidenceCol]) : NaN
    if (!map.has(key)) { map.set(key, label); best.set(key, Number.isFinite(conf) ? conf : -Infinity) }
    else if (Number.isFinite(conf) && conf > (best.get(key) ?? -Infinity)) { map.set(key, label); best.set(key, conf) }
  }
  return map
}

export interface ExtractStats {
  records: CleanRecord[]
  pairs: number
  withImage: number
  withSilver: number
  withHuman: number
}

/** Derive a human label per key from rating aggregates, per the user's choice. */
function ratingDerivedMap(root: string, hr: HumanRating, derivation: string): Map<string, string> {
  const map = new Map<string, string>()
  for (const row of parseAnnotations(join(root, hr.file))) {
    const key = String(row[hr.keyCol] ?? '')
    if (!key) continue
    const avg = hr.avgCol != null ? Number(row[hr.avgCol]) : NaN
    const good = hr.goodCol != null ? Number(row[hr.goodCol]) : NaN
    const total = hr.totalCol != null ? Number(row[hr.totalCol]) : NaN
    let label: string | null = null
    if (derivation.startsWith('average') && Number.isFinite(avg)) label = String(avg)
    else if (derivation.startsWith('good') && Number.isFinite(avg)) label = avg >= 0.5 ? 'good' : 'not-good'
    else if (derivation.startsWith('fraction') && Number.isFinite(good) && Number.isFinite(total) && total > 0) label = (good / total).toFixed(2)
    if (label != null) map.set(key, label)
  }
  return map
}

/** Join the dataset per the plan into normalized image-text records (optionally the first `limit`). */
export function joinDataset(root: string, plan: ExtractionPlan, decisions: ExtractDecisions = {}, limit?: number): ExtractStats {
  const names = new Map<string, string>()
  if (plan.classMap) {
    for (const row of parseAnnotations(join(root, plan.classMap.file))) {
      const k = String(row[plan.classMap.keyCol] ?? '')
      if (k) names.set(k, String(row[plan.classMap.nameCol] ?? k))
    }
  }
  const silver = plan.silver ? labelMap(root, plan.silver, names) : new Map<string, string>()
  const human = plan.human
    ? labelMap(root, plan.human, names)
    : plan.humanRating && decisions.goldDerivation && !decisions.goldDerivation.startsWith('leave')
      ? ratingDerivedMap(root, plan.humanRating, decisions.goldDerivation)
      : new Map<string, string>()

  const imageIndex = new Map<string, string>()
  for (const rel of walkImages(root)) {
    const b = basename(rel)
    imageIndex.set(b.toLowerCase(), rel)
    imageIndex.set(b.replace(IMAGE_EXT, '').toLowerCase(), rel)
  }

  let records: CleanRecord[] = []
  for (const row of parseAnnotations(join(root, plan.imageText.file))) {
    const key = String(row[plan.imageText.keyCol] ?? '')
    if (!key) continue
    const text = row[plan.imageText.textCol] == null ? null : String(row[plan.imageText.textCol])
    const image = imageIndex.get(key.toLowerCase()) ?? imageIndex.get(basename(key).replace(IMAGE_EXT, '').toLowerCase()) ?? key
    records.push({ id: key, image, text, silverLabel: silver.get(key) ?? null, humanLabel: human.get(key) ?? null, source: { key } })
  }
  // Optional sample size (the user chooses how many to extract from the original dataset).
  // The source file is often GROUPED (e.g. OID's dev.tsv lists all MODEL_0 rows, then
  // MODEL_1, …), so taking the first N would sample a single group. Take an evenly-spaced
  // (systematic) sample across the whole file instead, so it spans every group/model.
  if (limit != null && limit > 0 && records.length > limit) {
    const step = records.length / limit
    const sampled: CleanRecord[] = []
    for (let i = 0; i < limit; i++) sampled.push(records[Math.floor(i * step)])
    records = sampled
  }
  return {
    records,
    pairs: records.length,
    withImage: records.filter(r => imageIndex.has(r.id.toLowerCase())).length,
    withSilver: records.filter(r => r.silverLabel != null).length,
    withHuman: records.filter(r => r.humanLabel != null).length,
  }
}
