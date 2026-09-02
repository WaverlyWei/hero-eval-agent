/**
 * Shared, reusable "runs" of the two agent steps, so the standalone servers
 * (prep, grill) and the combined workflow server all drive the SAME logic.
 *
 * Each flow streams events through `push(run, event)` and resolves user answers
 * through `run.pendingResolve` (the server's /answer endpoint calls it). Flows do
 * NOT emit a terminal `done`/`error` — the caller decides what happens next
 * (e.g. the workflow continues from prep into grill).
 */

import type { ServerResponse } from 'node:http'
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { inspectDataset } from './inspect.ts'
import { bootPrepAgent } from './prep-agent.ts'
import { templateReport } from './prep-tools.ts'
import { proposeExtractionPlan, describePlan } from './extract.ts'
import { renderCsv, type CleanRecord } from './clean.ts'
import { computeLabelFacts, type LabelFacts } from './facts.ts'
import { bootGrillAgent } from './grill-agent.ts'
import type { GrillOption } from './grill-tools.ts'
import { bootHeroAgent } from './hero-agent.ts'
import type { HeroRunResult, HeroOidResult } from './hero-tools.ts'
import { existsSync } from 'node:fs'
import { MockAdapter, toolCallResponse, textResponse } from './mock-adapter.ts'
import { LlmAdapter } from '@deepseek-ai/dsh-llm'
import type { StreamChunk, LlmResolvedModelInfo } from '@deepseek-ai/dsh-llm'
import type { Agent } from '@deepseek-ai/dsh-agent'
import type { Context } from '@deepseek-ai/cordis'

export interface FlowRun {
  events: object[]
  subscriber: ServerResponse | null
  pendingResolve: ((choice: string) => void) | null
  done: boolean
}

export function push(run: FlowRun, event: object): void {
  run.events.push(event)
  if (run.subscriber) run.subscriber.write(`data: ${JSON.stringify(event)}\n\n`)
}

/** Pause between steps: ask the user to proceed. Resolves true unless they choose to stop. */
export function gate(run: FlowRun, question: string, proceedLabel: string): Promise<boolean> {
  return new Promise<boolean>((res) => {
    run.pendingResolve = (c) => { run.pendingResolve = null; res(!/stop/i.test(c)) }
    push(run, { type: 'gate', question, options: [{ label: proceedLabel }, { label: 'Stop here' }] })
  })
}

/** Stream assistant thoughts + tool calls from a running agent as its log grows. */
function stepStreamer(run: FlowRun, agent: Agent, textType: 'report' | 'thought') {
  let seen = 0
  return (): void => {
    const events = [...agent.session.events] as { type: string; data?: unknown }[]
    for (; seen < events.length; seen++) {
      const e = events[seen]
      if (e.type !== 'assistant/message') continue
      const content = (e.data as { message?: { content?: { type: string; text?: string; name?: string; arguments?: string }[] } })?.message?.content ?? []
      for (const b of content) {
        if (b.type === 'text' && b.text?.trim()) push(run, { type: textType, text: b.text.trim() })
        else if (b.type === 'tool-call') push(run, { type: 'tool-call', name: b.name })
      }
    }
  }
}

async function pollUntil(ctx: Context, agent: Agent, flush: () => void, runTask: Promise<void>): Promise<void> {
  void ctx
  const poll = setInterval(flush, 120)
  try { await runTask; flush() } finally { clearInterval(poll) }
}

/** STEP 1 — data preparation: inspect → report → choose → plan → (clarify) → extract. */
export async function runPrepFlow(run: FlowRun, dir: string, mock: boolean): Promise<boolean> {
  let flush = (): void => {}
  const askDecision = (question: string, options: { label: string; description?: string }[]): Promise<string> =>
    new Promise<string>((res) => { flush(); run.pendingResolve = (c) => { answers.push(c); run.pendingResolve = null; res(c) }; push(run, { type: 'decision', question, options }) })
  const answers: string[] = []

  const persist = async (records: CleanRecord[], summaryMd: string): Promise<{ output: string }> => {
    const outDir = join(dir, 'cleaned')
    await mkdir(outDir, { recursive: true })
    const output = join(outDir, 'dataset.jsonl')
    await writeFile(output, records.map(r => JSON.stringify(r)).join('\n') + '\n')
    await writeFile(join(outDir, 'dataset.csv'), renderCsv(records))
    await writeFile(join(outDir, 'summary.md'), summaryMd)
    // Preview an evenly-spread sample (not the first 4) so it reflects the whole
    // extract — the source file is grouped by model, so the first rows are all one model.
    const previewCount = Math.min(4, records.length)
    const preview = Array.from({ length: previewCount }, (_, i) => records[Math.floor(i * records.length / previewCount)])
    push(run, { type: 'result', output, pairs: records.length, withSilver: records.filter(r => r.silverLabel != null).length, withHuman: records.filter(r => r.humanLabel != null).length, sample: preview })
    return { output }
  }

  const inv = inspectDataset(dir)
  const readme = inv.docs[0]?.path
  const proposed = proposeExtractionPlan(inv)
  const plan = proposed?.plan
  const clarifications = proposed?.clarifications ?? []
  const clar = clarifications[0]
  const extractOptions = ['Image-text pairs with silver and human labels', 'Just the image-text pairs', 'Everything', 'Something else'].map(l => ({ label: l }))
  const planText = plan ? 'Here is my extraction plan:\n' + describePlan(plan).map(l => '  - ' + l).join('\n') : ''
  const proceedOpts = [{ label: 'Yes, extract' }, { label: 'No, cancel' }]
  const sizeOpts = [{ label: 'all', description: 'Extract every pair.' }, { label: 'a sample of 100', description: 'A small current-round sample (HERO uses n ≪ N).' }, { label: 'a sample of 500' }]
  const parseLimit = (s: string | undefined): number | undefined => { if (!s || s.startsWith('all')) return undefined; const m = s.match(/\d+/); return m ? Number(m[0]) : undefined }
  const mockScript = [
    toolCallResponse('c1', 'inspect_dataset', { dir }, 'Let me look inside the dataset.'),
    ...(readme ? [toolCallResponse('c2', 'read_doc', { dir, path: readme }, 'Reading the README to understand it.')] : []),
    toolCallResponse('c3', 'ask_user_decision', { question: 'What would you like me to extract from this dataset?', options: extractOptions }, templateReport(inv)),
    () => (answers[0] ?? '').startsWith('Something else') || !plan
      ? textResponse('Okay — tell me what you need and I can extract it.')
      : toolCallResponse('c4', 'propose_extraction_plan', { dir }, 'Working out how to join the files.'),
    ...(clar ? [toolCallResponse('c5', 'ask_user_decision', { question: clar.question, options: clar.options }, planText + '\n\nOne decision needs your call:')] : []),
    toolCallResponse('c5b', 'ask_user_decision', { question: 'How many pairs to extract from the dataset?', options: sizeOpts }, clar ? '' : planText),
    toolCallResponse('c6', 'ask_user_decision', { question: 'Proceed with this extraction plan?', options: proceedOpts }, 'Ready when you are.'),
    () => (answers.at(-1) ?? '').startsWith('No')
      ? textResponse('Cancelled, nothing extracted.')
      : toolCallResponse('c7', 'extract_dataset', { dir, ...(clar ? { gold_derivation: answers[1] } : {}), ...(parseLimit(answers.at(-2)) != null ? { limit: parseLimit(answers.at(-2)) } : {}) }, 'Extracting and writing the dataset now.'),
    textResponse('Extraction complete.'),
  ]

  const h = await bootPrepAgent({ sessionId: `prep-${Date.now()}`, deps: { askDecision, persist }, ...(mock ? { adapter: { provider: 'mock', model: 'mock', adapter: new MockAdapter(mockScript) } } : {}) })
  flush = stepStreamer(run, h.agent, 'report')
  try { await pollUntil(h.ctx, h.agent, flush, h.runTask(dir)) } finally { await h.dispose() }
  // Did we actually produce a dataset?
  try { computeLabelFacts(dir); return true } catch { return false }
}

const END_INTERVIEW = "✓ I've answered enough — wrap up now"
interface GrillQ { number: number; title: string; question: string; options: GrillOption[] }

/**
 * Interview questions that help the user UNDERSTAND their evaluation data and the
 * estimation challenge — grounded in the facts. They organically surface the
 * structure a strong estimator will need (multiple noisy silver labelers, a
 * scarce gold reference, features, prior rounds) WITHOUT naming any method. The
 * method (HERO) is introduced later, in Step 3. Each question can be ended early.
 */
function interviewQuestions(facts: LabelFacts): GrillQ[] {
  const end: GrillOption = { label: END_INTERVIEW, description: "Stop here; I'll write up what we've settled." }
  const withEnd = (opts: GrillOption[]): GrillOption[] => [...opts, end]
  const goldVals = (facts.humanValues.length ? facts.humanValues : facts.silverValues).slice(0, 3)
  return [
    { number: 1, title: 'What you want to estimate', question: `What model-performance number do you ultimately want out of this benchmark? The trusted "gold" values here are {${facts.humanValues.join(', ') || '—'}}.`,
      options: withEnd(goldVals.map(v => ({ label: `the rate of "${v}"`, description: `E.g. the fraction of items whose true label is "${v}".` }))) },
    { number: 2, title: 'The silver labels', question: 'The plentiful "silver" labels are your operational labels. Do they come from multiple labelers whose reliability might differ, or a single source?',
      options: withEnd([{ label: 'multiple labelers, reliability varies', description: 'Different crowd/vendor/model labelers — some more accurate than others.' }, { label: 'a single silver source', description: 'One model or one aggregate label per item.' }, { label: 'not sure', description: "We'll look at the data to find out." }]) },
    { number: 3, title: 'The gold labels', question: `There's a smaller set of "gold" labels (expert / trusted). How do you think of them relative to silver?`,
      options: withEnd([{ label: 'the trusted reference — but scarce', description: 'Gold is what you actually care about; there just isn\'t much of it.' }, { label: 'just another opinion', description: 'Gold and silver are on equal footing.' }]) },
    { number: 4, title: 'The main worry', question: 'Silver is plentiful but noisy; gold is trustworthy but scarce. For your estimate, which is the bigger concern?',
      options: withEnd([{ label: 'both — bias and precision', description: 'Noisy silver could skew the estimate AND scarce gold makes it imprecise.' }, { label: 'bias — noisy silver skews it', description: 'Averaging unreliable labelers could mislead.' }, { label: 'precision — too little gold', description: 'Not enough gold to resolve small differences.' }]) },
    { number: 5, title: 'Item features', question: 'Do your items come with extra features — prompt characteristics, categories, or metadata — beyond the image and caption?',
      options: withEnd([{ label: 'yes, we have features', description: 'Item-level covariates that might correlate with the outcome.' }, { label: 'no extra features', description: 'Just the image-text pair.' }]) },
    { number: 6, title: 'Prior rounds', question: 'Do you have labels from earlier evaluation rounds (historical data on similar items or the same labelers)?',
      options: withEnd([{ label: 'yes, historical rounds exist', description: 'Past evaluations of earlier model versions.' }, { label: 'no, just this round', description: 'This is the first / only round.' }]) },
  ]
}

/** Write up the user's understanding (may end early). Method-agnostic — HERO comes in Step 3. */
function composeProtocol(facts: LabelFacts, a: string[]): string {
  const rate = facts.agreementRate == null ? 'n/a' : `${(facts.agreementRate * 100).toFixed(0)}%`
  const at = (i: number) => (a[i] && a[i] !== END_INTERVIEW ? a[i] : '(not settled)')
  return [
    '# Evaluation Notes', '',
    '## Glossary', '',
    '- **silver labels** — the plentiful operational labels (crowd / vendor / model), of varying reliability.',
    '- **gold labels** — the scarce, trusted reference labels.', '',
    '## What we understand about this evaluation', '',
    `- **What we want to estimate:** ${at(0)}`,
    `- **Silver labels:** ${at(1)}`,
    `- **Gold labels:** ${at(2)}`,
    `- **Main estimation concern:** ${at(3)}`,
    `- **Item features / covariates:** ${at(4)}`,
    `- **Historical rounds:** ${at(5)}`, '',
    '## Dataset facts', '',
    `- items: ${facts.total} · with a silver label: ${facts.withSilver} · with a gold label: ${facts.withHuman}`,
    `- silver values: ${facts.silverValues.join(', ') || '—'} · gold values: ${facts.humanValues.join(', ') || '—'}`,
    `- current silver–gold agreement (where both exist): ${facts.agree}/${facts.comparable} (${rate})`,
  ].join('\n')
}

/** Stateful mock model for grilling: asks questions until the user wraps up, then writes the protocol. */
class GrillMock extends LlmAdapter {
  private turn = 0
  private wrote = false
  constructor(private st: { dir: string; questions: GrillQ[]; answers: string[]; makeProtocol: () => string; intro: string }) { super() }
  override resolveModel(provider: string, model: string): Promise<LlmResolvedModelInfo> {
    return Promise.resolve({ provider, id: model, name: model })
  }
  async *stream(): AsyncIterable<StreamChunk> {
    this.turn++
    const { dir, questions, answers } = this.st
    let chunks: StreamChunk[]
    if (this.turn === 1) chunks = toolCallResponse('g0', 'analyze_labels', { dir }, 'Let me compute the label facts first.')
    else if (this.wrote) chunks = textResponse('DONE: protocol written — we now agree on the data and the HERO eval protocol.')
    else if ((answers.length > 0 && answers.at(-1) === END_INTERVIEW) || answers.length >= questions.length) {
      this.wrote = true
      chunks = toolCallResponse('gw', 'write_protocol', { markdown: this.st.makeProtocol() }, 'Writing PROTOCOL.md from your answers.')
    } else {
      const idx = answers.length
      chunks = toolCallResponse('gq' + idx, 'ask_user_question', questions[idx], idx === 0 ? this.st.intro : '')
    }
    for (const c of chunks) yield c
  }
}

/** STEP 2 — grilling (HERO-centered): compute facts → interview (endable anytime) → write PROTOCOL.md. */
export async function runGrillFlow(run: FlowRun, dir: string, mock: boolean): Promise<void> {
  let flush = (): void => {}
  const answers: string[] = []
  let total = 0
  const ask = (q: { number: number; title: string; question: string; options: GrillOption[] }): Promise<string> =>
    new Promise<string>((res) => { flush(); run.pendingResolve = (c) => { answers.push(c); run.pendingResolve = null; res(c) }; push(run, { type: 'question', total, ...q }) })
  const writeProtocol = async (markdown: string): Promise<{ output: string }> => {
    const output = join(dir, 'PROTOCOL.md')
    await writeFile(output, markdown)
    push(run, { type: 'protocol', output, markdown })
    return { output }
  }

  const facts = computeLabelFacts(dir)
  const questions = interviewQuestions(facts)
  total = 8   // display upper bound (real LLM-driven runs ask ~6–8; mock asks its scripted set)
  const rate = facts.agreementRate == null ? 'n/a' : `${(facts.agreementRate * 100).toFixed(0)}%`
  const intro = `Here's the picture: ${facts.total} items, ${facts.withSilver} with a silver label, ${facts.withHuman} with a gold label; where both exist they agree ${facts.agree}/${facts.comparable} (${rate}). I'll ask you **6–8 short questions** to understand your data and what you want to estimate — you can pick "wrap up now" any time.`
  const adapter = new GrillMock({ dir, questions, answers, makeProtocol: () => composeProtocol(facts, answers), intro })

  const h = await bootGrillAgent({ sessionId: `grill-${Date.now()}`, deps: { ask, writeProtocol }, ...(mock ? { adapter: { provider: 'mock', model: 'mock', adapter } } : {}) })
  flush = stepStreamer(run, h.agent, 'thought')
  try { await pollUntil(h.ctx, h.agent, flush, h.runTask(dir)) } finally { await h.dispose() }
}

const HERO_REVEAL = [
  'Now for the method built for exactly your situation — HERO (History Enhanced RObust model evaluation).',
  '',
  'Your problem: you want µ = the true rate under the trusted GOLD labels, but gold is scarce, and just averaging the',
  'noisy SILVER labels is biased because labelers differ in reliability. HERO fixes this in two moves:',
  '  1) It uses your HISTORICAL gold to learn how reliable each silver labeler is (how often they’re right), then',
  '     re-weights the silver labels accordingly — removing the bias (HERO-1).',
  '  2) It uses your shared covariate (e.g. prompt features), whose average is known precisely from the large',
  '     historical set, as a control variate to shrink the estimate’s variance (HERO-2).',
  'The result is µ̂ with a confidence interval — reliable and sensitive. Let me run it on a dataset shaped like yours.',
].join('\n')

const HERO_REVEAL_OID = [
  'Now for the method built for exactly your situation — HERO (History Enhanced RObust model evaluation).',
  '',
  'You want µ = each caption model’s TRUE good-caption rate, P(its caption is good). In practice you score a fresh',
  'round CHEAPLY — a few raters per caption — which is biased: binarizing a noisy few-rater fraction distorts the rate.',
  'HERO fixes this in two moves:',
  '  1) It uses your HISTORICAL full-rating gold to learn how the cheap few-rater score distorts the truth, then',
  '     corrects the current cheap estimate accordingly — removing the bias (HERO-1).',
  '  2) It uses a shared covariate (here, how the OTHER models did on the same image), whose mean is known precisely',
  '     from the large historical set, as a control variate to shrink the estimate’s variance (HERO-2).',
  'The result is each model’s µ̂ with a confidence interval. Let me run it on your real OID caption data.',
].join('\n')

/** True when the folder holds the real OID Rated Image Captions v2 split files. */
export function hasOidData(dir: string): boolean {
  return ['train', 'dev', 'test'].every(s => existsSync(join(dir, `OID-rated-image-captions.v2.${s}.tsv`)))
}

/** STEP 3 — the HERO reveal: explain HERO → run it → report µ̂ + CI vs the baseline. */
export async function runHeroFlow(run: FlowRun, mock: boolean, dir?: string, mode: 'validation' | 'deployment' = 'validation', costPerHuman?: number, costPerAi?: number): Promise<void> {
  let flush = (): void => {}
  const onResult = (r: HeroRunResult): void => push(run, { type: 'hero-result', ...r })
  const onOidResult = (r: HeroOidResult): void => push(run, { type: 'hero-oid-result', ...r })
  const useOid = Boolean(dir && hasOidData(dir))

  const mockScript = useOid
    ? [
        toolCallResponse('h1', 'run_hero_oid', {}, HERO_REVEAL_OID),
        textResponse('DONE: each model’s HERO estimate with its confidence interval is above. Notice HERO pulls the biased cheap few-rater rate back toward the true full-rating rate — that’s the bias↓ (and variance↓) HERO is designed for.'),
      ]
    : [
        toolCallResponse('h1', 'run_hero', { scenario: 'demo' }, HERO_REVEAL),
        textResponse('DONE: HERO’s estimate with its confidence interval is above. Notice it corrects the biased majority-vote number and comes with a tight interval — that’s the bias↓ and variance↓ HERO is designed for.'),
      ]
  const h = await bootHeroAgent({
    sessionId: `hero-${Date.now()}`,
    deps: { onResult, onOidResult },
    ...(useOid ? { oid: { dir: dir as string, mode, costPerHuman, costPerAi } } : {}),
    ...(mock ? { adapter: { provider: 'mock', model: 'mock', adapter: new MockAdapter(mockScript) } } : {}),
  })
  flush = stepStreamer(run, h.agent, 'thought')
  try { await pollUntil(h.ctx, h.agent, flush, h.runTask()) } finally { await h.dispose() }
}
