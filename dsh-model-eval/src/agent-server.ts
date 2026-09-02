/**
 * Web UI for the HARNESS-NATIVE agent loop.
 *
 * Unlike src/server.ts (which drives our pipeline), this server boots the
 * harness agent (src/agent.ts `bootAgent`) and lets you WATCH the model run the
 * loop: each assistant thought and tool call streams to the browser over SSE as
 * it happens, and when the agent routes a case to a human, the page shows label
 * buttons — the click resolves the tool's `askHuman` promise and the loop
 * continues.
 *
 *   npm run agent-ui        then open http://127.0.0.1:5174
 *
 * A "mock" toggle runs the loop with a scripted model + stub labeler (no API,
 * no cost) so the whole flow — including the browser human-handoff — is
 * verifiable for free. Real runs need DEEPSEEK_API_KEY + balance.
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
import { MockAdapter, toolCallResponse, textResponse } from './mock-adapter.ts'

const HERE = dirname(fileURLToPath(import.meta.url))
const ROOT = resolve(HERE, '..')
const IMAGES_DIR = resolve(ROOT, 'results', 'images')
const UI_HTML = resolve(HERE, 'agent-ui.html')
const PORT = Number(process.env.PORT ?? 5174)

const EXT: Record<ImageMediaType, string> = {
  'image/png': 'png', 'image/jpeg': 'jpg', 'image/webp': 'webp', 'image/gif': 'gif',
}
const isMediaType = (x: unknown): x is ImageMediaType =>
  x === 'image/png' || x === 'image/jpeg' || x === 'image/webp' || x === 'image/gif'

interface Run {
  events: object[]
  subscriber: ServerResponse | null
  pendingResolve: ((label: Label) => void) | null
  lastHumanAnswer?: Label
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
  const text = Buffer.concat(chunks).toString('utf8')
  return text ? (JSON.parse(text) as Record<string, unknown>) : {}
}

const sendJson = (res: ServerResponse, status: number, body: unknown): void => {
  res.writeHead(status, { 'content-type': 'application/json' })
  res.end(JSON.stringify(body))
}

/** A canned "passes disagree" outcome so mock mode always exercises the human handoff. */
const MOCK_OUTCOME: AiOutcome = {
  consensusLabel: 'uncertain',
  agreed: false,
  samples: [
    { label: 'uncertain', reason: 'ambiguous', reasoning: 'mock pass 1 reasoning trace' },
    { label: 'mismatch', reason: 'unclear', reasoning: 'mock pass 2 reasoning trace' },
  ],
}

async function runAgent(
  run: Run,
  params: { caption: string; imagePath: string; passes: number; mock: boolean },
): Promise<void> {
  // Flush any assistant steps recorded so far (assigned once the agent is booted).
  let flushSteps = (): void => {}

  const askHuman = (caption: string, imagePath: string): Promise<Label> =>
    new Promise<Label>((res) => {
      flushSteps() // show the thoughts/tool-calls that led here BEFORE the prompt
      run.pendingResolve = (label) => { run.lastHumanAnswer = label; run.pendingResolve = null; res(label) }
      push(run, { type: 'need-human', caption, imagePath })
    })

  const mockAdapter = new MockAdapter([
    toolCallResponse('c1', 'label_caption_image',
      { caption: params.caption, image_path: params.imagePath, passes: params.passes },
      'Labeling the pair a few times…'),
    toolCallResponse('c2', 'request_human_label',
      { caption: params.caption, image_path: params.imagePath },
      'The passes disagree — routing to a human.'),
    () => toolCallResponse('c3', 'record_result',
      { caption: params.caption, image_path: params.imagePath, human_label: run.lastHumanAnswer ?? 'uncertain' },
      'Recording with your label.'),
    textResponse('DONE: recorded (mock run).'),
  ])

  const h = await bootAgent({
    sessionId: `agentui-${Date.now()}`,
    ...(params.mock
      ? { adapter: { provider: 'mock', model: 'mock', adapter: mockAdapter }, deps: { askHuman, label: async () => MOCK_OUTCOME } }
      : { deps: { askHuman } }),
  })

  // Stream assistant thoughts + tool calls as the session log grows.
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
    await h.runTask({ caption: params.caption, imagePath: params.imagePath })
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
          res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' })
          res.end(await readFile(UI_HTML, 'utf8'))
          return
        }
        if (req.method === 'GET' && url.pathname === '/api/config') {
          sendJson(res, 200, { hasKey })
          return
        }

        if (req.method === 'POST' && url.pathname === '/api/agent/start') {
          const body = await readBody(req)
          const caption = typeof body.caption === 'string' ? body.caption : ''
          const mediaType = body.mediaType
          const imageBase64 = typeof body.imageBase64 === 'string' ? body.imageBase64 : ''
          if (!caption || !imageBase64 || !isMediaType(mediaType)) {
            sendJson(res, 400, { error: 'caption, imageBase64, and a valid mediaType are required' })
            return
          }
          const mock = body.mock === true || !hasKey
          const passes = typeof body.passes === 'number' ? body.passes : 2
          const data = new Uint8Array(Buffer.from(imageBase64, 'base64'))
          const sha = createHash('sha256').update(data).digest('hex').slice(0, 16)
          const imagePath = resolve(IMAGES_DIR, `${sha}.${EXT[mediaType]}`)
          await mkdir(IMAGES_DIR, { recursive: true })
          await writeFile(imagePath, data)

          const runId = randomUUID()
          const run: Run = { events: [], subscriber: null, pendingResolve: null, done: false }
          runs.set(runId, run)
          void runAgent(run, { caption, imagePath, passes, mock })
          sendJson(res, 200, { runId, mock })
          return
        }

        if (req.method === 'GET' && url.pathname === '/api/agent/stream') {
          const run = runs.get(url.searchParams.get('runId') ?? '')
          if (!run) { res.writeHead(404); res.end(); return }
          res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive' })
          for (const e of run.events) res.write(`data: ${JSON.stringify(e)}\n\n`)
          if (run.done) { res.end(); return }
          run.subscriber = res
          req.on('close', () => { if (run.subscriber === res) run.subscriber = null })
          return
        }

        if (req.method === 'POST' && url.pathname === '/api/agent/answer') {
          const body = await readBody(req)
          const run = runs.get(typeof body.runId === 'string' ? body.runId : '')
          const label = body.label
          if (!run || (label !== 'match' && label !== 'mismatch' && label !== 'uncertain')) {
            sendJson(res, 400, { error: 'valid runId and label required' })
            return
          }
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
    process.stdout.write(`\n  agent-loop UI  →  http://127.0.0.1:${PORT}\n`)
    process.stdout.write(hasKey ? '  DeepSeek key: loaded (real runs cost tokens; toggle Mock for free)\n\n' : '  no key — runs in MOCK mode only\n\n')
  })
}

main().catch((err: unknown) => {
  process.stderr.write(`\nagent server failed: ${err instanceof Error ? err.message : String(err)}\n`)
  process.exitCode = 1
})
