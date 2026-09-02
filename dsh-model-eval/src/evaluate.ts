/**
 * The evaluation loop, now with a real routing DECISION instead of a coin flip.
 *
 *   caption + image
 *        │
 *        ├─ run the AI labeler N times (self-consistency), capturing each
 *        │  pass's label + reasoning trace
 *        │
 *        ├─ reliable?  = did the passes agree?
 *        │   ├─ yes → trust the AI label
 *        │   └─ no  → DEFER to a human (the passes disagree → low reliability)
 *        │
 *        └─ record { samples, ai (consensus), reliable, human?, agreement }
 *
 * This is the first cut of HERO-style routing: "route to a human when the
 * model's own reasoning is unreliable." Self-consistency (do the passes agree?)
 * is a simple, model-agnostic reliability proxy; later steps can replace it
 * with a judge over the reasoning trace, or your HERO method.
 *
 * The older flat-probability coin flip is kept as `strategy: 'coin'` so you can
 * compare the two.
 */

import { createInterface } from 'node:readline/promises'
import { stdin, stdout } from 'node:process'
import { labelCaptionImage, type AiLabel, type Label, type EvalContext } from './deepseek.ts'

export interface EvalInput {
  caption: string
  imagePath: string
}

export type RoutingStrategy = 'self-consistency' | 'coin'

export interface EvalRecord {
  timestamp: string
  caption: string
  imagePath: string
  strategy: RoutingStrategy
  /** The label we'd ship if we trusted the AI (consensus of the passes). */
  ai: AiLabel
  /** Every AI pass (self-consistency only), for transparency/audit. */
  samples?: AiLabel[]
  /** Did the AI passes agree? null under the coin strategy. */
  reliable: boolean | null
  /** Human-readable explanation of the routing decision. */
  routingReason: string
  deferredToHuman: boolean
  humanLabel?: Label
  /** null when not deferred; otherwise whether human agreed with the AI. */
  agreement: boolean | null
}

/** Just the AI + routing decision, before any human step. */
export interface RoutingResult {
  strategy: RoutingStrategy
  ai: AiLabel
  samples?: AiLabel[]
  reliable: boolean | null
  routingReason: string
  deferredToHuman: boolean
}

export interface EvaluateOptions {
  strategy?: RoutingStrategy
  /** Self-consistency: number of AI passes. Default 2. */
  samples?: number
  /** Sampling temperature for the passes (>0 so they can differ). Default 0.8. */
  temperature?: number
  /** Coin strategy: probability of deferring. Default 0.5. */
  deferProb?: number
  /** Skip the DeepSeek call; use stub labels (pipeline testing). */
  dryRun?: boolean
  /** Injectable RNG (0..1), for tests and dry runs. */
  random?: () => number
  askHuman?: (input: EvalInput, result: RoutingResult) => Promise<Label>
}

const LABELS: readonly Label[] = ['match', 'mismatch', 'uncertain']

/** Most frequent label; ties resolve to the earliest-seen. */
function consensus(labels: Label[]): Label {
  const counts = new Map<Label, number>()
  for (const l of labels) counts.set(l, (counts.get(l) ?? 0) + 1)
  let best = labels[0]
  let bestN = 0
  for (const l of labels) {
    const n = counts.get(l)!
    if (n > bestN) { best = l; bestN = n }
  }
  return best
}

/** A fake AI label for dry runs, pseudo-random so passes can disagree. */
function stubLabel(random: () => number): AiLabel {
  const label = LABELS[Math.floor(random() * LABELS.length)]
  return { label, reason: '(dry run — stub label)', reasoning: '(dry run — no reasoning trace)', raw: '' }
}

/** Run the AI labeler and decide routing, without any human interaction. */
export async function runAiAndRoute(
  ev: EvalContext,
  input: EvalInput,
  options: EvaluateOptions = {},
): Promise<RoutingResult> {
  const strategy = options.strategy ?? 'self-consistency'
  const random = options.random ?? Math.random
  const dryRun = options.dryRun ?? false

  const labelOnce = async (temperature: number): Promise<AiLabel> =>
    dryRun ? stubLabel(random) : labelCaptionImage(ev, input.caption, input.imagePath, { temperature })

  if (strategy === 'coin') {
    const ai = await labelOnce(0)
    const deferredToHuman = random() < (options.deferProb ?? 0.5)
    return {
      strategy, ai, reliable: null, deferredToHuman,
      routingReason: deferredToHuman ? 'random coin flip → deferred' : 'random coin flip → accepted',
    }
  }

  // self-consistency
  const n = Math.max(2, options.samples ?? 2)
  const temperature = options.temperature ?? 0.8
  const samples: AiLabel[] = []
  for (let i = 0; i < n; i++) samples.push(await labelOnce(temperature))

  const labels = samples.map(s => s.label)
  const reliable = labels.every(l => l === labels[0])
  const winner = consensus(labels)
  // Present the consensus label, paired with the reasoning of a matching pass.
  const ai = samples.find(s => s.label === winner) ?? samples[0]

  return {
    strategy,
    ai,
    samples,
    reliable,
    deferredToHuman: !reliable,
    routingReason: reliable
      ? `all ${n} AI passes agreed on "${winner}" → reliable, accepted`
      : `AI passes disagreed (${labels.join(', ')}) → unreliable, deferred to human`,
  }
}

/** Default terminal prompt for a human label. */
async function promptHumanLabel(input: EvalInput, result: RoutingResult): Promise<Label> {
  const rl = createInterface({ input: stdin, output: stdout })
  try {
    stdout.write('\n──────── deferred to human ────────\n')
    stdout.write(`  caption: ${input.caption}\n`)
    stdout.write(`  image:   ${input.imagePath}\n`)
    stdout.write(`  why:     ${result.routingReason}\n`)
    stdout.write(`  AI said: ${result.ai.label}${result.ai.reason ? ` (${result.ai.reason})` : ''}\n`)
    while (true) {
      const answer = (await rl.question('  your label [match / mismatch / uncertain]: ')).trim().toLowerCase()
      if ((LABELS as string[]).includes(answer)) return answer as Label
      stdout.write('  please type exactly: match, mismatch, or uncertain\n')
    }
  } finally {
    rl.close()
  }
}

/** Run the full evaluation (AI + routing + optional human) for one pair. */
export async function evaluatePair(
  ev: EvalContext,
  input: EvalInput,
  options: EvaluateOptions = {},
): Promise<EvalRecord> {
  const routing = await runAiAndRoute(ev, input, options)
  const askHuman = options.askHuman ?? promptHumanLabel

  let humanLabel: Label | undefined
  let agreement: boolean | null = null
  if (routing.deferredToHuman) {
    humanLabel = await askHuman(input, routing)
    agreement = humanLabel === routing.ai.label
  }

  return {
    timestamp: new Date().toISOString(),
    caption: input.caption,
    imagePath: input.imagePath,
    strategy: routing.strategy,
    ai: routing.ai,
    ...(routing.samples ? { samples: routing.samples } : {}),
    reliable: routing.reliable,
    routingReason: routing.routingReason,
    deferredToHuman: routing.deferredToHuman,
    ...(humanLabel ? { humanLabel } : {}),
    agreement,
  }
}
