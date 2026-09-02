/**
 * Web UI for the INTERACTIVE cleaning agent.
 *
 * You point it at a benchmark folder on disk; the harness agent analyzes it and
 * then ASKS YOU the decisions (which column is the image, which is the caption,
 * whether to drop uncaptioned images) as buttons in the page. Your click resolves
 * the agent's `ask_user_decision` tool and it continues, finally writing the
 * cleaned dataset.
 *
 *   npm run clean-ui        then open http://127.0.0.1:5176
 *
 * A Mock toggle scripts the model (free) so the interaction is demoable without
 * an API balance; the analysis and the writing are real either way.
 */

import { createServer } from 'node:http'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { readFile } from 'node:fs/promises'
import { dirname, resolve, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { randomUUID } from 'node:crypto'
import process from 'node:process'
import 'dotenv/config'
import { analyzeBenchmark } from './clean.ts'
import { bootCleanAgent, persistToDir } from './clean-agent.ts'
import { MockAdapter, toolCallResponse, textResponse } from './mock-adapter.ts'

const HERE = dirname(fileURLToPath(import.meta.url))
const ROOT = resolve(HERE, '..')
const UI_HTML = resolve(HERE, 'clean-ui.html')
const PORT = Number(process.env.PORT ?? 5176)

interface Run {
  events: object[]
  subscriber: ServerResponse | null
  pendingResolve: ((choice: string) => void) | null
  answers: string[]
  done: boolean
}
const runs = new Map<string, Run>()

function push(run: Run, event: object): void {
  run.events.push(event)
  if (run.subscriber) run.subscriber.write(`data: ${JSON.stringify(event)}\n\n`)
}
async function readBody(req: IncomingMessage): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = []
  for await (const c of req) chunks.push(c as Buffer)
  const t = Buffer.concat(chunks).toString('utf8')
  return t ? (JSON.parse(t) as Record<string, unknown>) : {}
}
const sendJson = (res: ServerResponse, s: number, b: unknown): void => { res.writeHead(s, { 'content-type': 'application/json' }); res.end(JSON.stringify(b)) }

async function runClean(run: Run, dir: string, mock: boolean): Promise<void> {
  let flushSteps = (): void => {}
  const askDecision = (question: string, options: string[]): Promise<string> =>
    new Promise<string>((res) => {
      flushSteps()
      run.pendingResolve = (choice) => { run.answers.push(choice); run.pendingResolve = null; res(choice) }
      push(run, { type: 'decision', question, options })
    })

  // Build the mock script from the REAL analysis so it offers the real columns.
  const a = analyzeBenchmark(dir)
  const cols = a.columns.map(c => c.key)
  const order = (first: string | null) => first ? [first, ...cols.filter(c => c !== first)] : cols
  const mockScript = [
    toolCallResponse('c1', 'analyze_benchmark', { dir }, 'Let me inspect the benchmark folder.'),
    toolCallResponse('c2', 'ask_user_decision', { question: 'Which column is the image?', options: order(a.detected.image) }, 'Confirming the image column.'),
    toolCallResponse('c3', 'ask_user_decision', { question: 'Which column is the caption (the text)?', options: order(a.detected.text) }, 'And the caption column.'),
    toolCallResponse('c4', 'ask_user_decision', { question: 'Which column is the MODEL (silver) label — the LM\'s rating of the match?', options: order(a.detected.silver) }, 'Which column holds the model label?'),
    toolCallResponse('c5', 'ask_user_decision', { question: 'Which column is the HUMAN label?', options: order(a.detected.human) }, 'And the human label.'),
    toolCallResponse('c6', 'ask_user_decision', { question: 'Some images may have no caption. Keep them (flagged) or drop them?', options: ['Keep & flag', 'Drop'] }, 'How should I handle uncaptioned images?'),
    () => toolCallResponse('c7', 'write_cleaned_dataset', {
      dir, image_col: run.answers[0], text_col: run.answers[1],
      ...(run.answers[2] ? { silver_col: run.answers[2] } : {}),
      ...(run.answers[3] ? { human_col: run.answers[3] } : {}),
      drop_missing_caption: run.answers[4] === 'Drop',
    }, 'Writing the cleaned dataset with your choices.'),
    textResponse('DONE: benchmark cleaned with your decisions.'),
  ]

  const h = await bootCleanAgent({
    sessionId: `cleanui-${Date.now()}`,
    deps: { askDecision, persist: persistToDir(join(dir, 'cleaned')) },
    ...(mock ? { adapter: { provider: 'mock', model: 'mock', adapter: new MockAdapter(mockScript) } } : {}),
  })

  let seen = 0
  flushSteps = (): void => {
    const events = [...h.agent.session.events] as { type: string; data?: unknown }[]
    for (; seen < events.length; seen++) {
      const e = events[seen]
      if (e.type !== 'assistant/message') continue
      const content = (e.data as { message?: { content?: { type: string; text?: string; name?: string; arguments?: string }[] } })?.message?.content ?? []
      for (const b of content) {
        if (b.type === 'text' && b.text?.trim()) push(run, { type: 'thought', text: b.text.trim() })
        else if (b.type === 'tool-call') push(run, { type: 'tool-call', name: b.name, args: b.arguments })
      }
    }
  }
  const poll = setInterval(() => flushSteps(), 120)
  try {
    await h.runTask(dir)
    flushSteps()
    push(run, { type: 'done' })
  } catch (err) {
    push(run, { type: 'error', message: err instanceof Error ? err.message : String(err) })
  } finally {
    clearInterval(poll)
    run.done = true
    run.subscriber?.end()
    await h.dispose()
  }
}

async function main(): Promise<void> {
  const hasKey = Boolean(process.env.DEEPSEEK_API_KEY)
  const server = createServer((req, res) => {
    void (async () => {
      try {
        const url = new URL(req.url ?? '/', `http://${req.headers.host}`)
        if (req.method === 'GET' && url.pathname === '/') {
          res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' }); res.end(await readFile(UI_HTML, 'utf8')); return
        }
        if (req.method === 'GET' && url.pathname === '/api/config') { sendJson(res, 200, { hasKey, defaultDir: 'benchmark' }); return }

        if (req.method === 'POST' && url.pathname === '/api/clean/start') {
          const body = await readBody(req)
          const dir = resolve(ROOT, typeof body.dir === 'string' && body.dir ? body.dir : 'benchmark')
          let analysis
          try { analysis = analyzeBenchmark(dir) } catch (e) { sendJson(res, 400, { error: e instanceof Error ? e.message : String(e) }); return }
          const mock = body.mock === true || !hasKey
          const runId = randomUUID()
          const run: Run = { events: [], subscriber: null, pendingResolve: null, answers: [], done: false }
          runs.set(runId, run)
          void runClean(run, dir, mock)
          sendJson(res, 200, { runId, mock, dir, preview: { images: analysis.images.length, annotationFile: analysis.annotationFile, columns: analysis.columns, detected: analysis.detected } })
          return
        }
        if (req.method === 'GET' && url.pathname === '/api/clean/stream') {
          const run = runs.get(url.searchParams.get('runId') ?? '')
          if (!run) { res.writeHead(404); res.end(); return }
          res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive' })
          for (const e of run.events) res.write(`data: ${JSON.stringify(e)}\n\n`)
          if (run.done) { res.end(); return }
          run.subscriber = res
          req.on('close', () => { if (run.subscriber === res) run.subscriber = null })
          return
        }
        if (req.method === 'POST' && url.pathname === '/api/clean/answer') {
          const body = await readBody(req)
          const run = runs.get(typeof body.runId === 'string' ? body.runId : '')
          const choice = typeof body.choice === 'string' ? body.choice : ''
          if (!run || !choice) { sendJson(res, 400, { error: 'valid runId and choice required' }); return }
          run.pendingResolve?.(choice)
          sendJson(res, 200, { ok: true })
          return
        }
        res.writeHead(404); res.end('not found')
      } catch (err) { sendJson(res, 500, { error: err instanceof Error ? err.message : String(err) }) }
    })()
  })
  server.listen(PORT, '127.0.0.1', () => {
    process.stdout.write(`\n  cleaning agent UI  →  http://127.0.0.1:${PORT}\n`)
    process.stdout.write(hasKey ? '  DeepSeek key: loaded (real runs cost a little; toggle Mock for free)\n\n' : '  no key — MOCK mode (analysis + writing are still real)\n\n')
  })
}

main().catch((err: unknown) => { process.stderr.write(`\nclean server failed: ${err instanceof Error ? err.message : String(err)}\n`); process.exitCode = 1 })
