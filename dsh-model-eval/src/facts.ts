/**
 * Compute FACTS about a prepared dataset, so the grilling agent can ground its
 * questions in real numbers/examples instead of asking the user to look things up.
 *
 * Reads the prep step's output (`<dir>/cleaned/dataset.jsonl`): image-text pairs
 * with `silverLabel` (model) and `humanLabel`.
 */

import { readFileSync, existsSync } from 'node:fs'
import { join } from 'node:path'
import type { CleanRecord } from './clean.ts'

export interface LabelFacts {
  datasetPath: string
  total: number
  withText: number
  withSilver: number
  withHuman: number
  missingText: number
  missingSilver: number
  missingHuman: number
  silverValues: string[]
  humanValues: string[]
  numericLabels: boolean
  /** pairs where both labels are present (the comparable set) */
  comparable: number
  agree: number
  disagree: number
  agreementRate: number | null
  /** up to 3 concrete silver≠human rows, for stress-testing questions */
  disagreements: { text: string | null; silver: string | null; human: string | null }[]
}

/** Accept a dataset dir (uses <dir>/cleaned/dataset.jsonl) or a direct .jsonl path. */
export function resolveDatasetPath(dir: string): string {
  return dir.endsWith('.jsonl') ? dir : join(dir, 'cleaned', 'dataset.jsonl')
}

export function computeLabelFacts(dir: string): LabelFacts {
  const datasetPath = resolveDatasetPath(dir)
  if (!existsSync(datasetPath)) {
    throw new Error(`no prepared dataset at ${datasetPath} — run the data-prep step first`)
  }
  const records = readFileSync(datasetPath, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l) as CleanRecord)
  const distinct = (vals: (string | null)[]) => [...new Set(vals.filter((v): v is string => v != null))].slice(0, 8)
  const silverVals = records.map(r => r.silverLabel)
  const humanVals = records.map(r => r.humanLabel)
  const silverValues = distinct(silverVals)
  const humanValues = distinct(humanVals)
  const numericLabels = [...silverValues, ...humanValues].length > 0
    && [...silverValues, ...humanValues].every(v => v !== '' && Number.isFinite(Number(v)))

  const comparableRows = records.filter(r => r.silverLabel != null && r.humanLabel != null)
  const agreeRows = comparableRows.filter(r => r.silverLabel === r.humanLabel)
  const disagreeRows = comparableRows.filter(r => r.silverLabel !== r.humanLabel)

  return {
    datasetPath,
    total: records.length,
    withText: records.filter(r => r.text != null).length,
    withSilver: records.filter(r => r.silverLabel != null).length,
    withHuman: records.filter(r => r.humanLabel != null).length,
    missingText: records.filter(r => r.text == null).length,
    missingSilver: records.filter(r => r.silverLabel == null).length,
    missingHuman: records.filter(r => r.humanLabel == null).length,
    silverValues,
    humanValues,
    numericLabels,
    comparable: comparableRows.length,
    agree: agreeRows.length,
    disagree: disagreeRows.length,
    agreementRate: comparableRows.length ? agreeRows.length / comparableRows.length : null,
    disagreements: disagreeRows.slice(0, 3).map(r => ({ text: r.text, silver: r.silverLabel, human: r.humanLabel })),
  }
}
