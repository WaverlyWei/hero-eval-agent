/**
 * Batch web UI for the harness-native eval agent.
 *
 * Upload a folder of images + a caption.txt (one caption per line, matched to
 * images in order). Each pair is run through the harness agent loop
 * (src/agent.ts `bootAgent`): the DeepSeek model labels, judges reliability,
 * and routes uncertain cases to a human. The page streams each pair's steps,
 * shows the image + caption side by side when a human is needed, and keeps a
 * live scoreboard: progress, human-labeling cost ($10 per human label), and
 * AI cost (from token usage).
 *
 *   npm run batch        then open http://127.0.0.1:5175
 *
 * A Mock toggle runs a scripted model (free) that defers every other pair, so
 * the whole flow + scoreboard is demoable without an API balance.
 */

import { createServer } from 'node:http'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { readFile, mkdir, writeFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createHash, randomUUID } from 'node:crypto'
import process from 'node:process'
import 'dotenv/config'
import type { ImageMediaType } from '@deepseek-ai/dsh-attachment'
import { bootAgent } from './agent.ts'
import type { Label } from './deepseek.ts'
import type { AiOutcome } from './harness-tools.ts'
import type { EvalRecord } from './evaluate.ts'
import { MockAdapter, toolCallResponse, textResponse } from './mock-adapter.ts'

const HERE = dirname(fileURLToPath(import.meta.url))
const ROOT = resolve(HERE, '..')
const IMAGES_DIR = resolve(ROOT, 'results', 'images')
const UI_HTML = resolve(HERE, 'batch-ui.html')
const PORT = Number(process.env.PORT ?? 5175)

// DeepSeek V4 Flash pricing (per million tokens); vision is billed at flash rates.
const PRICE_IN = 0.14 / 1_000_000
const PRICE_OUT = 0.28 / 1_000_000
const HUMAN_COST_PER_LABEL = 10

const EXT: Record<ImageMediaType, string> = { 'image/png': 'png', 'image/jpeg': 'jpg', 'image/webp': 'webp', 'image/gif': 'gif' }
const isMediaType = (x: unknown): x is ImageMediaType =>
  x === 'image/png' || x === 'image/jpeg' || x === 'image/webp' || x === 'image/gif'

interface Totals {
  total: number
  completed: number
  autoAccepted: number
  humanLabels: number
  aiFallback: number
  tokensIn: number
  tokensOut: number
  spent: number
}

interface BatchRun {
  events: object[]
  subscriber: ServerResponse | null
  pendingResolve: ((label: Label) => void) | null
  lastHumanAnswer?: Label
  budget: number
  totals: Totals
  done: boolean
}

interface Pair { index: number; caption: string; imageBase64: string; mediaType: ImageMediaType; name: string }

const runs = new Map<string, BatchRun>()

function push(run: BatchRun, event: object): void {
  run.events.push(event)
  if (run.subscriber) run.subscriber.write(`data: ${JSON.stringify(event)}\n\n`)
}

function scoreboard(run: BatchRun): void {
  const t = run.totals
  push(run, {
    type: 'scoreboard',
    total: t.total,
    completed: t.completed,
    autoAccepted: t.autoAccepted,
    humanLabels: t.humanLabels,
    aiFallback: t.aiFallback,
    budget: run.budget,
    spent: t.spent,
    remaining: run.budget - t.spent,
    humanCost: t.spent,
    aiCost: t.tokensIn * PRICE_IN + t.tokensOut * PRICE_OUT,
    tokensIn: t.tokensIn,
    tokensOut: t.tokensOut,
  })
}

async function readBody(req: IncomingMessage): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = []
  for await (const c of req) chunks.push(c as Buffer)
  const text = Buffer.concat(chunks).toString('utf8')
  return text ? (JSON.parse(text) as Record<string, unknown>) : {}
}

const sendJson = (res: ServerResponse, status: number, body: unknown): void => {
  res.writeHead(status, { 'content-type': 'application/json' })
  res.end(JSON.stringify(body))
}

function mockOutcome(defer: boolean): AiOutcome {
  return defer
    ? { consensusLabel: 'uncertain', agreed: false, samples: [
        { label: 'uncertain', reason: 'ambiguous', reasoning: 'mock pass 1' },
        { label: 'mismatch', reason: 'unclear', reasoning: 'mock pass 2' }] }
    : { consensusLabel: 'match', agreed: true, samples: [
        { label: 'match', reason: 'clear', reasoning: 'mock pass 1' },
        { label: 'match', reason: 'clear', reasoning: 'mock pass 2' }] }
}

async function processPair(run: BatchRun, pair: Pair, mock: boolean): Promise<void> {
  push(run, { type: 'pair-start', index: pair.index, caption: pair.caption, name: pair.name })

  const data = new Uint8Array(Buffer.from(pair.imageBase64, 'base64'))
  const sha = createHash('sha256').update(data).digest('hex').slice(0, 16)
  const imagePath = resolve(IMAGES_DIR, `${sha}.${EXT[pair.mediaType]}`)
  await mkdir(IMAGES_DIR, { recursive: true })
  await writeFile(imagePath, data)

  let flushSteps = (): void => {}
  // Budget-aware human sourcing: grant a human label only while budget remains.
  const askHuman = (caption: string): Promise<Label | null> => {
    if (run.totals.spent + HUMAN_COST_PER_LABEL > run.budget) {
      push(run, { type: 'over-budget', index: pair.index })
      return Promise.resolve(null) // no budget → decline; the agent uses its own label
    }
    return new Promise<Label>((res) => {
      flushSteps()
      run.pendingResolve = (label) => {
        run.totals.spent += HUMAN_COST_PER_LABEL
        run.lastHumanAnswer = label
        run.pendingResolve = null
        res(label)
      }
      push(run, { type: 'need-human', index: pair.index, caption })
    })
  }

  let captured: EvalRecord | undefined
  const record = async (r: EvalRecord): Promise<void> => {
    captured = r
    await mkdir(dirname(resolve(ROOT, 'results', 'records.jsonl')), { recursive: true })
    await writeFile(resolve(ROOT, 'results', 'records.jsonl'),
      JSON.stringify(r) + '\n', { flag: 'a' })
  }

  // Mock: every other pair is "unreliable" (a human candidate); whether it
  // actually reaches a human depends on the remaining budget (checked here the
  // same way askHuman checks it at runtime).
  const candidate = pair.index % 2 === 1
  const grant = candidate && run.totals.spent + HUMAN_COST_PER_LABEL <= run.budget
  const label1 = toolCallResponse('c1', 'label_caption_image', { caption: pair.caption, image_path: imagePath, passes: 2 }, 'Labeling…')
  const mockScript = !candidate
    ? [label1, toolCallResponse('c2', 'record_result', { caption: pair.caption, image_path: imagePath }, 'Passes agree — accepting the AI label.'), textResponse('DONE (mock).')]
    : grant
      ? [label1,
         toolCallResponse('c2', 'request_human_label', { caption: pair.caption, image_path: imagePath }, 'Passes disagree — routing to a human.'),
         () => toolCallResponse('c3', 'record_result', { caption: pair.caption, image_path: imagePath, human_label: run.lastHumanAnswer ?? 'uncertain' }, 'Recording with the human label.'),
         textResponse('DONE (mock).')]
      : [label1,
         toolCallResponse('c2', 'request_human_label', { caption: pair.caption, image_path: imagePath }, 'Passes disagree — checking for a human…'),
         toolCallResponse('c3', 'record_result', { caption: pair.caption, image_path: imagePath }, 'No human budget left — recording my own label.'),
         textResponse('DONE (mock, AI fallback).')]

  const h = await bootAgent({
    sessionId: `batch-${Date.now()}-${pair.index}`,
    onUsage: (u) => { run.totals.tokensIn += u.inputTokens; run.totals.tokensOut += u.outputTokens },
    ...(mock
      ? { adapter: { provider: 'mock', model: 'mock', adapter: new MockAdapter(mockScript) }, deps: { askHuman, record, label: async () => mockOutcome(candidate) } }
      : { deps: { askHuman, record } }),
  })

  let seen = 0
  flushSteps = (): void => {
    const events = [...h.agent.session.events] as { type: string; data?: unknown }[]
    for (; seen < events.length; seen++) {
      const e = events[seen]
      if (e.type !== 'assistant/message') continue
      const d = e.data as { message?: { content?: { type: string; text?: string; name?: string; arguments?: string }[] }; usage?: { inputTokens: number; outputTokens: number } }
      if (d.usage) { run.totals.tokensIn += d.usage.inputTokens; run.totals.tokensOut += d.usage.outputTokens }
      for (const b of d.message?.content ?? []) {
        if (b.type === 'text' && b.text?.trim()) push(run, { type: 'thought', index: pair.index, text: b.text.trim() })
        else if (b.type === 'tool-call') push(run, { type: 'tool-call', index: pair.index, name: b.name, args: b.arguments })
      }
    }
  }
  const poll = setInterval(() => flushSteps(), 120)

  try {
    await h.runTask({ caption: pair.caption, imagePath })
    flushSteps()
  } finally {
    clearInterval(poll)
    await h.dispose()
  }

  run.totals.completed += 1
  const kind = captured?.deferredToHuman ? 'human' : captured?.reliable ? 'accepted' : 'fallback'
  if (kind === 'human') run.totals.humanLabels += 1
  else if (kind === 'accepted') run.totals.autoAccepted += 1
  else run.totals.aiFallback += 1
  push(run, {
    type: 'pair-done',
    index: pair.index,
    kind,
    aiLabel: captured?.ai.label,
    reliable: captured?.reliable,
    deferred: captured?.deferredToHuman ?? false,
    humanLabel: captured?.humanLabel,
    agreement: captured?.agreement ?? null,
  })
  scoreboard(run)
}

async function runBatch(run: BatchRun, pairs: Pair[], mock: boolean): Promise<void> {
  scoreboard(run)
  try {
    for (const pair of pairs) await processPair(run, pair, mock)
    push(run, { type: 'batch-done' })
  } catch (err) {
    push(run, { type: 'error', message: err instanceof Error ? err.message : String(err) })
  } finally {
    run.done = true
    run.subscriber?.end()
  }
}

async function main(): Promise<void> {
  const hasKey = Boolean(process.env.DEEPSEEK_API_KEY)

  const server = createServer((req, res) => {
    void (async () => {
      try {
        const url = new URL(req.url ?? '/', `http://${req.headers.host}`)

        if (req.method === 'GET' && url.pathname === '/') {
          res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' })
          res.end(await readFile(UI_HTML, 'utf8'))
          return
        }
        if (req.method === 'GET' && url.pathname === '/api/config') {
          sendJson(res, 200, { hasKey, humanCostPerLabel: HUMAN_COST_PER_LABEL })
          return
        }

        if (req.method === 'POST' && url.pathname === '/api/batch/start') {
          const body = await readBody(req)
          const captions = Array.isArray(body.captions) ? (body.captions as unknown[]).map(String) : []
          const rawImages = Array.isArray(body.images) ? (body.images as { base64?: unknown; mediaType?: unknown; name?: unknown }[]) : []
          if (rawImages.length === 0) { sendJson(res, 400, { error: 'no images uploaded' }); return }
          if (captions.length < rawImages.length) { sendJson(res, 400, { error: `caption.txt has ${captions.length} lines but ${rawImages.length} images were uploaded` }); return }

          const pairs: Pair[] = []
          for (let i = 0; i < rawImages.length; i++) {
            const img = rawImages[i]
            if (typeof img.base64 !== 'string' || !isMediaType(img.mediaType)) { sendJson(res, 400, { error: `image ${i + 1} is invalid` }); return }
            pairs.push({ index: i, caption: captions[i], imageBase64: img.base64, mediaType: img.mediaType, name: typeof img.name === 'string' ? img.name : `image ${i + 1}` })
          }

          const mock = body.mock === true || !hasKey
          const budget = typeof body.budget === 'number' && body.budget >= 0 ? body.budget : 20
          const runId = randomUUID()
          const run: BatchRun = {
            events: [], subscriber: null, pendingResolve: null, done: false,
            budget,
            totals: { total: pairs.length, completed: 0, autoAccepted: 0, humanLabels: 0, aiFallback: 0, tokensIn: 0, tokensOut: 0, spent: 0 },
          }
          runs.set(runId, run)
          void runBatch(run, pairs, mock)
          sendJson(res, 200, { runId, mock, budget, pairs: pairs.map(p => ({ index: p.index, caption: p.caption, name: p.name })) })
          return
        }

        if (req.method === 'GET' && url.pathname === '/api/batch/stream') {
          const run = runs.get(url.searchParams.get('runId') ?? '')
          if (!run) { res.writeHead(404); res.end(); return }
          res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive' })
          for (const e of run.events) res.write(`data: ${JSON.stringify(e)}\n\n`)
          if (run.done) { res.end(); return }
          run.subscriber = res
          req.on('close', () => { if (run.subscriber === res) run.subscriber = null })
          return
        }

        if (req.method === 'POST' && url.pathname === '/api/batch/answer') {
          const body = await readBody(req)
          const run = runs.get(typeof body.runId === 'string' ? body.runId : '')
          const label = body.label
          if (!run || (label !== 'match' && label !== 'mismatch' && label !== 'uncertain')) { sendJson(res, 400, { error: 'valid runId and label required' }); return }
          run.pendingResolve?.(label)
          sendJson(res, 200, { ok: true })
          return
        }

        res.writeHead(404); res.end('not found')
      } catch (err) {
        sendJson(res, 500, { error: err instanceof Error ? err.message : String(err) })
      }
    })()
  })

  server.listen(PORT, '127.0.0.1', () => {
    process.stdout.write(`\n  batch eval UI  →  http://127.0.0.1:${PORT}\n`)
    process.stdout.write(hasKey ? '  DeepSeek key: loaded (real runs cost tokens; toggle Mock for free)\n\n' : '  no key — runs in MOCK mode only\n\n')
  })
}

main().catch((err: unknown) => {
  process.stderr.write(`\nbatch server failed: ${err instanceof Error ? err.message : String(err)}\n`)
  process.exitCode = 1
})
