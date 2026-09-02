/**
 * Real-data adapter: OID Rated Image Captions v2  →  HERO inputs.
 *
 * The dataset (README.me) has one row per (image, caption) pair:
 *   IMAGE_KEY, CAPTION_PRED, COUNT_RATINGS, COUNT_GOOD_RATINGS,
 *   ROUNDED_AVG_USER_RATING, MODEL   (MODEL_0 … MODEL_3)
 * Up to 10 humans answered "Is this caption good for the image?" per pair;
 * a pair's goodness fraction is COUNT_GOOD_RATINGS / COUNT_RATINGS.
 *
 * HERO mapping we build here (confirmed with the HERO author):
 *   • item i            = an IMAGE.
 *   • silver labeler j  = MODEL_j.  Zij = 1 iff model j's caption for image i
 *                         is "good" (goodFrac ≥ goodThreshold); null if model j
 *                         did not caption image i.  → genuine multi-labeler.
 *   • gold Yi           = "is image i well-captionable" — observed only where a
 *                         caption was rated by ≥ goldMinRaters people (precise):
 *                         1 iff the best such caption is good, 0 iff even the
 *                         best well-rated caption is not good, null otherwise.
 *   • covariate Xi      = mean caption length (chars) across the models' captions
 *                         for image i — an image-difficulty proxy shared across
 *                         rounds, used by HERO-2 for variance reduction.
 *   • historical round  = train split (large N, gives calibration + m̂ₓ).
 *   • current round     = dev + test splits (the evaluation set).
 *
 * A model's good-caption rate (the estimand) is then reported two ways:
 *   naive  = mean over that model's captions of Zij (raw, uncalibrated);
 *   HERO   = via the calibrated per-model reliability αj = P(Z=1|Y=1) and the
 *            de-noised captionability rate µ̂ = E[Y].
 */

import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { parseAnnotations } from './clean.ts'
import { makeRng } from './hero-sim.ts'
import type { Bit, HeroHistorical, HeroCurrent, SilverMatrix } from './hero.ts'

export const MODELS = ['MODEL_0', 'MODEL_1', 'MODEL_2', 'MODEL_3'] as const
export type ModelId = typeof MODELS[number]

export interface OidPair {
  imageKey: string
  caption: string
  countRatings: number
  countGood: number
  goodFrac: number
  model: string
}

export interface AdapterOptions {
  /** Zij = 1 iff goodFrac ≥ this. Default 0.5. */
  goodThreshold?: number
  /** A pair counts toward gold only if rated by at least this many people. Default 10. */
  goldMinRaters?: number
  /** Cap the number of images per split (after grouping), for quick runs. */
  limitImages?: number
}

export interface OidHeroInputs {
  hist: HeroHistorical
  cur: HeroCurrent
  numLabelers: number
  models: readonly string[]
  /** Diagnostics for reporting. */
  stats: {
    histImages: number
    curImages: number
    goldImages: number
    perModelPairs: number[]
    /** naive good-caption rate per model on the CURRENT set (mean of Zij). */
    naiveRateCurrent: (number | null)[]
    coverage: number[] // fraction of current images each model captioned
  }
}

/** Parse one split's TSV into typed pair records. */
export function readSplit(path: string): OidPair[] {
  const rows = parseAnnotations(path)
  const out: OidPair[] = []
  for (const r of rows) {
    const imageKey = String(r.IMAGE_KEY ?? '').trim()
    const model = String(r.MODEL ?? '').trim()
    if (!imageKey || !model) continue
    const countRatings = Number(r.COUNT_RATINGS ?? 0)
    const countGood = Number(r.COUNT_GOOD_RATINGS ?? 0)
    if (!(countRatings > 0)) continue
    out.push({
      imageKey,
      caption: String(r.CAPTION_PRED ?? ''),
      countRatings,
      countGood,
      goodFrac: countGood / countRatings,
      model,
    })
  }
  return out
}

interface ImageGroup {
  key: string
  byModel: Map<string, OidPair>
  meanCaptionLen: number
}

/** Group a split's pairs by image; keep the highest-rated pair per (image, model). */
function groupByImage(pairs: OidPair[], limitImages?: number): ImageGroup[] {
  const groups = new Map<string, Map<string, OidPair>>()
  for (const p of pairs) {
    let g = groups.get(p.imageKey)
    if (!g) { g = new Map(); groups.set(p.imageKey, g) }
    const prev = g.get(p.model)
    // If a model appears twice for an image, prefer the more-rated (more reliable) row.
    if (!prev || p.countRatings > prev.countRatings) g.set(p.model, p)
  }
  const list: ImageGroup[] = []
  for (const [key, byModel] of groups) {
    const lens = [...byModel.values()].map(p => p.caption.length)
    list.push({ key, byModel, meanCaptionLen: lens.reduce((a, b) => a + b, 0) / lens.length })
  }
  list.sort((a, b) => (a.key < b.key ? -1 : 1)) // deterministic
  return limitImages != null ? list.slice(0, limitImages) : list
}

/** Zij for image group: 1 good / 0 not-good / null model absent. */
function silverRow(g: ImageGroup, thr: number): (Bit | null)[] {
  return MODELS.map(m => {
    const p = g.byModel.get(m)
    if (!p) return null
    return (p.goodFrac >= thr ? 1 : 0) as Bit
  })
}

/** gold Yi for a historical image: needs ≥1 caption with enough raters to be "gold". */
function goldLabel(g: ImageGroup, thr: number, minRaters: number): Bit | null {
  const wellRated = [...g.byModel.values()].filter(p => p.countRatings >= minRaters)
  if (wellRated.length === 0) return null
  const bestGood = Math.max(...wellRated.map(p => p.goodFrac))
  return (bestGood >= thr ? 1 : 0) as Bit
}

/**
 * Build HERO inputs from the three split files in `dir`.
 * Historical = train; current = dev + test.
 */
export function buildOidHeroInputs(dir: string, opts: AdapterOptions = {}): OidHeroInputs {
  const thr = opts.goodThreshold ?? 0.5
  const minRaters = opts.goldMinRaters ?? 10
  const file = (split: string) => join(dir, `OID-rated-image-captions.v2.${split}.tsv`)
  for (const s of ['train', 'dev', 'test']) {
    if (!existsSync(file(s))) throw new Error(`missing split file: ${file(s)}`)
  }

  const trainGroups = groupByImage(readSplit(file('train')), opts.limitImages)
  const curGroups = groupByImage(
    [...readSplit(file('dev')), ...readSplit(file('test'))],
    opts.limitImages,
  )

  // Historical: silver + gold + covariate.
  const histSilver: SilverMatrix = []
  const histGold: (Bit | null)[] = []
  const histX: number[] = []
  let goldImages = 0
  for (const g of trainGroups) {
    histSilver.push(silverRow(g, thr))
    const y = goldLabel(g, thr, minRaters)
    if (y != null) goldImages++
    histGold.push(y)
    histX.push(g.meanCaptionLen)
  }

  // Current: silver + covariate (no gold used at estimation time).
  const curSilver: SilverMatrix = []
  const curX: number[] = []
  for (const g of curGroups) {
    curSilver.push(silverRow(g, thr))
    curX.push(g.meanCaptionLen)
  }

  // Diagnostics: per-model naive good-caption rate + coverage on the current set.
  const perModelPairs = MODELS.map(() => 0)
  const good = MODELS.map(() => 0)
  const seen = MODELS.map(() => 0)
  for (const row of curSilver) {
    row.forEach((z, j) => { if (z != null) { seen[j]++; perModelPairs[j]++; if (z === 1) good[j]++ } })
  }
  const naiveRateCurrent = MODELS.map((_, j) => (seen[j] ? good[j] / seen[j] : null))
  const coverage = MODELS.map((_, j) => seen[j] / Math.max(1, curSilver.length))

  return {
    hist: { silver: histSilver, gold: histGold, x: histX },
    cur: { silver: curSilver, x: curX },
    numLabelers: MODELS.length,
    models: MODELS,
    stats: {
      histImages: trainGroups.length,
      curImages: curGroups.length,
      goldImages,
      perModelPairs,
      naiveRateCurrent,
      coverage,
    },
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Per-model mode: estimate ONE model's true good-caption rate µ = E[Y].
//
// The estimand you asked for. Here the model is the SUBJECT under evaluation and
// the human raters are the labeling process. Real HERO structure needs a cheap,
// biased "silver" that differs from an expensive "gold": we take
//   gold  Yᵢ = full-rating verdict  (all COUNT_RATINGS raters — the truth)
//   silver Zᵢ = a CHEAP verdict from only k subsampled raters (biased by the
//               nonlinearity of binarizing a noisy few-rater fraction).
// Gold is observed only on the historical (train) round; the current round is
// scored cheaply (k raters) and HERO recovers the true rate from it. Covariate
// Xᵢ = the mean goodness of the OTHER models on the same image (image difficulty),
// which is why the multi-model structure still earns its keep (variance ↓).
// ─────────────────────────────────────────────────────────────────────────────

export interface PerModelOptions extends AdapterOptions {
  /** How many raters the "cheap" silver verdict sees. Default 3. */
  cheapRaters?: number
  /** RNG seed for the subsample. Default 42. */
  seed?: number
}

export interface OidPerModelInputs {
  hist: HeroHistorical
  cur: HeroCurrent
  numLabelers: 1
  targetModel: string
  /** Per-current-item full-rating verdict — the expensive "truth" we recover cheaply. */
  curGold: Bit[]
  stats: {
    histPairs: number
    histGoldPairs: number
    curPairs: number
    /** mean of full-rating verdicts on current = expensive truth rate. */
    truthRate: number
    /** mean of cheap k-rater silver on current = naive (biased) estimate. */
    naiveCheapRate: number
    cheapRaters: number
    /** total human ratings actually collected on this model's current pairs (Σ COUNT_RATINGS). */
    curFullRatings: number
    /** total human ratings behind the reused historical gold subset. */
    goldRatings: number
    /** mean raters per current pair (the "full-precision" per-item human budget). */
    fullRatersMean: number
  }
}

/** Cheap verdict: draw k of this pair's rater votes (without replacement) and binarize. */
function cheapVerdict(p: OidPair, k: number, thr: number, rng: () => number): Bit {
  const n = Math.round(p.countRatings)
  const goods = Math.round(p.countGood)
  if (n <= k) return (p.goodFrac >= thr ? 1 : 0) as Bit // fewer raters than budget → use all
  // Fisher–Yates partial shuffle over an array of `goods` ones and n−goods zeros.
  const votes = new Array<number>(n)
  for (let i = 0; i < n; i++) votes[i] = i < goods ? 1 : 0
  let good = 0
  for (let i = 0; i < k; i++) {
    const j = i + Math.floor(rng() * (n - i))
    const tmp = votes[i]; votes[i] = votes[j]; votes[j] = tmp
    good += votes[i]
  }
  return (good / k >= thr ? 1 : 0) as Bit
}

/** Build the leave-one-out "other models' mean goodness" covariate for an image. */
function otherModelsMean(g: ImageGroup, target: string): number {
  const others = [...g.byModel.entries()].filter(([m]) => m !== target).map(([, p]) => p.goodFrac)
  return others.length ? others.reduce((a, b) => a + b, 0) / others.length : 0.5
}

export function buildOidPerModelInputs(
  dir: string,
  targetModel: string,
  opts: PerModelOptions = {},
): OidPerModelInputs {
  const thr = opts.goodThreshold ?? 0.5
  const minRaters = opts.goldMinRaters ?? 10
  const k = opts.cheapRaters ?? 3
  const rng = makeRng(opts.seed ?? 42)
  const file = (split: string) => join(dir, `OID-rated-image-captions.v2.${split}.tsv`)
  for (const s of ['train', 'dev', 'test']) {
    if (!existsSync(file(s))) throw new Error(`missing split file: ${file(s)}`)
  }

  const trainGroups = groupByImage(readSplit(file('train')), opts.limitImages)
  const curGroups = groupByImage(
    [...readSplit(file('dev')), ...readSplit(file('test'))],
    opts.limitImages,
  )

  // Historical: cheap silver + full-rating gold (where precise) + covariate.
  const histSilver: SilverMatrix = []
  const histGold: (Bit | null)[] = []
  const histX: number[] = []
  let histGoldPairs = 0
  let goldRatings = 0
  for (const g of trainGroups) {
    const p = g.byModel.get(targetModel)
    if (!p) continue
    histSilver.push([cheapVerdict(p, k, thr, rng)])
    const gold = p.countRatings >= minRaters ? ((p.goodFrac >= thr ? 1 : 0) as Bit) : null
    if (gold != null) { histGoldPairs++; goldRatings += Math.round(p.countRatings) }
    histGold.push(gold)
    histX.push(otherModelsMean(g, targetModel))
  }

  // Current: cheap silver + covariate; keep full-rating verdict as the hidden truth.
  const curSilver: SilverMatrix = []
  const curX: number[] = []
  const curGold: Bit[] = []
  let curFullRatings = 0
  for (const g of curGroups) {
    const p = g.byModel.get(targetModel)
    if (!p) continue
    curSilver.push([cheapVerdict(p, k, thr, rng)])
    curX.push(otherModelsMean(g, targetModel))
    curGold.push((p.goodFrac >= thr ? 1 : 0) as Bit)
    curFullRatings += Math.round(p.countRatings)
  }

  const meanBits = (a: (Bit | null)[]) => {
    const v = a.filter((z): z is Bit => z != null)
    return v.length ? v.reduce<number>((s, z) => s + z, 0) / v.length : 0
  }
  return {
    hist: { silver: histSilver, gold: histGold, x: histX },
    cur: { silver: curSilver, x: curX },
    numLabelers: 1,
    targetModel,
    curGold,
    stats: {
      histPairs: histSilver.length,
      histGoldPairs,
      curPairs: curSilver.length,
      truthRate: meanBits(curGold),
      naiveCheapRate: meanBits(curSilver.map(r => r[0])),
      cheapRaters: k,
      curFullRatings,
      goldRatings,
      fullRatersMean: curSilver.length ? curFullRatings / curSilver.length : 0,
    },
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Pooled mode: ONE estimand µ = E[Y] over ALL captions in the round (every model
// pooled). This is HERO's canonical single-number summary — the caption system's
// true good-caption rate — with a single confidence interval, not one per model.
// Same silver/gold/covariate construction as per-model, but every (image, model)
// caption becomes an item.
// ─────────────────────────────────────────────────────────────────────────────

export interface OidPooledInputs {
  hist: HeroHistorical
  cur: HeroCurrent
  numLabelers: 1
  curGold: Bit[]
  stats: OidPerModelInputs['stats']
}

export function buildOidPooledInputs(dir: string, opts: PerModelOptions = {}): OidPooledInputs {
  const thr = opts.goodThreshold ?? 0.5
  const minRaters = opts.goldMinRaters ?? 10
  const k = opts.cheapRaters ?? 3
  const rng = makeRng(opts.seed ?? 42)
  const file = (split: string) => join(dir, `OID-rated-image-captions.v2.${split}.tsv`)
  for (const s of ['train', 'dev', 'test']) {
    if (!existsSync(file(s))) throw new Error(`missing split file: ${file(s)}`)
  }
  const trainGroups = groupByImage(readSplit(file('train')), opts.limitImages)
  const curGroups = groupByImage([...readSplit(file('dev')), ...readSplit(file('test'))], opts.limitImages)

  const histSilver: SilverMatrix = []
  const histGold: (Bit | null)[] = []
  const histX: number[] = []
  let histGoldPairs = 0, goldRatings = 0
  for (const g of trainGroups) {
    for (const [m, p] of g.byModel) {
      histSilver.push([cheapVerdict(p, k, thr, rng)])
      const gold = p.countRatings >= minRaters ? ((p.goodFrac >= thr ? 1 : 0) as Bit) : null
      if (gold != null) { histGoldPairs++; goldRatings += Math.round(p.countRatings) }
      histGold.push(gold)
      histX.push(otherModelsMean(g, m))
    }
  }

  const curSilver: SilverMatrix = []
  const curX: number[] = []
  const curGold: Bit[] = []
  let curFullRatings = 0
  for (const g of curGroups) {
    for (const [m, p] of g.byModel) {
      curSilver.push([cheapVerdict(p, k, thr, rng)])
      curX.push(otherModelsMean(g, m))
      curGold.push((p.goodFrac >= thr ? 1 : 0) as Bit)
      curFullRatings += Math.round(p.countRatings)
    }
  }

  const meanBits = (a: (Bit | null)[]) => {
    const v = a.filter((z): z is Bit => z != null)
    return v.length ? v.reduce<number>((s, z) => s + z, 0) / v.length : 0
  }
  return {
    hist: { silver: histSilver, gold: histGold, x: histX },
    cur: { silver: curSilver, x: curX },
    numLabelers: 1,
    curGold,
    stats: {
      histPairs: histSilver.length,
      histGoldPairs,
      curPairs: curSilver.length,
      truthRate: meanBits(curGold),
      naiveCheapRate: meanBits(curSilver.map(r => r[0])),
      cheapRaters: k,
      curFullRatings,
      goldRatings,
      fullRatersMean: curSilver.length ? curFullRatings / curSilver.length : 0,
    },
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Example gallery: a few real (image, caption) pairs from the dev split, with a
// thumbnail URL looked up from the .meta file, plus the overall good-rate — so
// the UI can SHOW users what their data looks like after Step 1.
// ─────────────────────────────────────────────────────────────────────────────

export interface OidExample {
  imageKey: string
  caption: string
  model: string
  countRatings: number
  countGood: number
  goodFrac: number
  good: boolean
  thumbUrl: string | null
  origUrl: string | null   // fallback if the thumbnail 404s
  title?: string
}
export interface OidExamplesResult {
  examples: OidExample[]
  goodRate: number   // fraction of dev captions rated good (goodFrac ≥ 0.5)
  total: number      // dev captions considered
}

export function oidExamples(dir: string, n = 6, thr = 0.5): OidExamplesResult {
  const devPath = join(dir, 'OID-rated-image-captions.v2.dev.tsv')
  if (!existsSync(devPath)) return { examples: [], goodRate: 0, total: 0 }
  const dev = readSplit(devPath)

  // Index image thumbnails from the meta file (one row per image). The `.meta`
  // file is TAB-separated, so parse it as TSV directly (parseAnnotations would
  // treat the .meta extension as CSV and miss every column).
  const metaPath = devPath + '.meta'
  const thumb = new Map<string, { url: string | null; orig: string | null; title?: string }>()
  if (existsSync(metaPath)) {
    const lines = readFileSync(metaPath, 'utf8').split('\n').filter(l => l.trim())
    const header = (lines[0] ?? '').split('\t').map(h => h.trim())
    const ki = header.indexOf('IMAGE_KEY'), thi = header.indexOf('Thumbnail300KURL'), oi = header.indexOf('OriginalURL'), tti = header.indexOf('Title')
    for (let i = 1; i < lines.length; i++) {
      const c = lines[i].split('\t')
      const k = (c[ki] ?? '').trim()
      if (!k) continue
      const orig = (c[oi] ?? '').trim() || null
      const url = (c[thi] ?? '').trim() || orig
      thumb.set(k, { url, orig, title: (c[tti] ?? '').trim() || undefined })
    }
  }

  // Only examples that HAVE a thumbnail (skip ones we can't show), spread across the file.
  const pool = dev.filter(p => thumb.get(p.imageKey)?.url)
  const picks: OidPair[] = []
  const step = Math.max(1, Math.floor(pool.length / n))
  for (let i = 0; i < pool.length && picks.length < n; i += step) picks.push(pool[i])

  const good = dev.filter(p => p.goodFrac >= thr).length
  return {
    examples: picks.map(p => {
      const m = thumb.get(p.imageKey)
      return {
        imageKey: p.imageKey, caption: p.caption, model: p.model,
        countRatings: p.countRatings, countGood: p.countGood, goodFrac: p.goodFrac,
        good: p.goodFrac >= thr, thumbUrl: m?.url ?? null, origUrl: m?.orig ?? null, title: m?.title,
      }
    }),
    goodRate: dev.length ? good / dev.length : 0,
    total: dev.length,
  }
}
