/**
 * Generic, labeler-ID-aware adapter — the REAL-WORLD HERO input format.
 *
 * HERO's core needs MULTIPLE silver labelers per item, each with its own id, so it can estimate
 * per-labeler reliability (αⱼ, βⱼ) from historical gold. The OID dataset does NOT carry rater/labeler
 * ids (its human ratings are pre-aggregated as COUNT_GOOD/COUNT_RATINGS, and MODEL is the caption
 * generator, not the rater), so `oid-adapter.ts` can only build a single pseudo-labeler (J = 1) — it's
 * a DEMO of the pipeline, not a faithful multi-labeler HERO run.
 *
 * This adapter ingests the standard "long" table that real evaluation pipelines produce:
 *
 *   item_id | labeler_id | silver | [gold] | [round] | [x]
 *   --------+------------+--------+--------+---------+----
 *   img_001 | vendorA    |   1    |   1    |  hist   | 0.3
 *   img_001 | modelB     |   0    |   1    |  hist   | 0.3
 *   img_002 | vendorA    |   1    |        |  cur    | 0.7
 *   ...
 *
 * and builds a true multi-column SilverMatrix (columns = distinct labelers), so hero() estimates a
 * separate (αⱼ, βⱼ) per labeler — exactly the mechanism the OID demo cannot exercise.
 */

import { parseAnnotations } from './clean.ts'
import type { Bit, HeroHistorical, HeroCurrent, SilverMatrix } from './hero.ts'

export interface LabelerColumns {
  item: string
  labeler: string
  silver: string
  gold?: string
  round?: string      // values matching /hist|train/i → historical; else current
  x?: string          // covariate for HERO-2
}

export interface LabelerTableResult {
  hist: HeroHistorical
  cur: HeroCurrent
  numLabelers: number
  labelers: string[]
  stats: { histItems: number; curItems: number; goldItems: number; labelsPerItemHist: number; labelsPerItemCur: number }
}

/** Parse a cell into a 0/1 bit (accepts 1/0, good/bad, yes/no, true/false, pos/neg); else null. */
function toBit(v: unknown): Bit | null {
  if (v == null || v === '') return null
  const s = String(v).trim().toLowerCase()
  if (['1', 'good', 'yes', 'true', 'pos', 'positive'].includes(s)) return 1
  if (['0', 'bad', 'no', 'false', 'neg', 'negative', 'not-good', 'not good'].includes(s)) return 0
  const n = Number(s)
  if (n === 1) return 1
  if (n === 0) return 0
  return null
}

const isHistorical = (v: unknown): boolean => /hist|train|past|prior/i.test(String(v ?? ''))

interface Round { silver: SilverMatrix; gold: (Bit | null)[]; x: number[]; items: string[] }

function buildRound(rows: Record<string, unknown>[], labelers: string[], cols: LabelerColumns): Round {
  const labelerIndex = new Map(labelers.map((l, j) => [l, j]))
  const itemOrder: string[] = []
  const itemIndex = new Map<string, number>()
  const silver: SilverMatrix = []
  const gold: (Bit | null)[] = []
  const xSum: number[] = []
  const xCnt: number[] = []

  for (const r of rows) {
    const item = String(r[cols.item] ?? '')
    const lab = String(r[cols.labeler] ?? '')
    if (!item || !labelerIndex.has(lab)) continue
    let i = itemIndex.get(item)
    if (i == null) {
      i = itemOrder.length; itemIndex.set(item, i); itemOrder.push(item)
      silver.push(new Array<Bit | null>(labelers.length).fill(null))
      gold.push(null); xSum.push(0); xCnt.push(0)
    }
    silver[i][labelerIndex.get(lab)!] = toBit(r[cols.silver])
    if (cols.gold) { const g = toBit(r[cols.gold]); if (g != null) gold[i] = g }
    if (cols.x) { const xv = Number(r[cols.x]); if (Number.isFinite(xv)) { xSum[i] += xv; xCnt[i]++ } }
  }
  const xMeanAll = xCnt.reduce((s, _, i) => s + (xCnt[i] ? xSum[i] / xCnt[i] : 0), 0) / Math.max(1, itemOrder.length)
  const x = itemOrder.map((_, i) => (xCnt[i] ? xSum[i] / xCnt[i] : xMeanAll))
  return { silver, gold, x, items: itemOrder }
}

/** Build multi-labeler HERO inputs from a long table (already parsed into rows). */
export function buildHeroFromRows(rows: Record<string, unknown>[], cols: LabelerColumns): LabelerTableResult {
  const labelers = [...new Set(rows.map(r => String(r[cols.labeler] ?? '')).filter(Boolean))].sort()

  let histRows = rows, curRows = rows
  const roundCol = cols.round, goldCol = cols.gold
  if (roundCol) {
    histRows = rows.filter(r => isHistorical(r[roundCol]))
    curRows = rows.filter(r => !isHistorical(r[roundCol]))
  } else if (goldCol) {
    // No round column: rows that carry a gold label anchor the historical set; everything is scored as current.
    histRows = rows.filter(r => toBit(r[goldCol]) != null)
    curRows = rows
  }

  const h = buildRound(histRows, labelers, cols)
  const c = buildRound(curRows, labelers, cols)
  const nonNull = (m: SilverMatrix) => m.reduce((s, row) => s + row.filter(v => v != null).length, 0)
  return {
    hist: { silver: h.silver, gold: h.gold, x: h.x },
    cur: { silver: c.silver, x: c.x },
    numLabelers: labelers.length,
    labelers,
    stats: {
      histItems: h.items.length,
      curItems: c.items.length,
      goldItems: h.gold.filter(g => g != null).length,
      labelsPerItemHist: h.items.length ? nonNull(h.silver) / h.items.length : 0,
      labelsPerItemCur: c.items.length ? nonNull(c.silver) / c.items.length : 0,
    },
  }
}

/** Auto-detect column names from a long table's headers (override any of them explicitly).
 *  Columns are claimed in order and removed from the pool, so e.g. "silver" never grabs "labeler_id". */
export function detectColumns(rows: Record<string, unknown>[], overrides: Partial<LabelerColumns> = {}): LabelerColumns {
  const pool = [...new Set(rows.flatMap(r => Object.keys(r)))]
  const claim = (given: string | undefined, res: RegExp[]): string | undefined => {
    let col = given && pool.includes(given) ? given : undefined
    for (const re of res) { if (col) break; col = pool.find(c => re.test(c)) }
    if (col) pool.splice(pool.indexOf(col), 1)  // remove so later fields can't reuse it
    return col
  }
  const labeler = claim(overrides.labeler, [/^(labeler|annotator|rater|worker|judge)([_\s]?id)?$/i, /labeler|annotator|rater|worker|judge|vendor|source|model/i])
  const gold    = claim(overrides.gold,    [/^gold$/i, /gold|truth|expert|target|^y$/i])
  const round   = claim(overrides.round,   [/^(round|split|phase|period|batch)$/i, /round|split|phase|period|batch/i])
  const item    = claim(overrides.item,    [/^(item|image|example|instance|prompt)([_\s]?id)?$/i, /item|image|example|instance|prompt|key|^id$/i])
  const silver  = claim(overrides.silver,  [/^(silver|z)$/i, /silver|rating|vote|pred|score|^label$/i])
  const x       = claim(overrides.x,       [/^x$/i, /covariate|feature|difficulty|length/i])
  return { item: item ?? pool[0], labeler: labeler ?? pool[0], silver: silver ?? pool[0], gold, round, x }
}

/** Convenience: read a CSV/TSV/JSONL long table from disk and build HERO inputs. */
export function buildHeroFromTable(path: string, overrides: Partial<LabelerColumns> = {}): LabelerTableResult & { cols: LabelerColumns } {
  const rows = parseAnnotations(path)
  const cols = detectColumns(rows, overrides)
  return { ...buildHeroFromRows(rows, cols), cols }
}
