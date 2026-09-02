/**
 * Web UI for the GRILLING agent (Step 2), standalone.
 * Orchestration lives in src/flows.ts (`runGrillFlow`).
 *
 *   npm run grill        then open http://127.0.0.1:5178
 */

import { createServer } from 'node:http'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { readFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { randomUUID } from 'node:crypto'
import process from 'node:process'
import 'dotenv/config'
import { computeLabelFacts } from './facts.ts'
import { type FlowRun, push, runGrillFlow } from './flows.ts'

const HERE = dirname(fileURLToPath(import.meta.url))
const ROOT = resolve(HERE, '..')
const UI_HTML = resolve(HERE, 'grill-ui.html')
const PORT = Number(process.env.PORT ?? 5178)

const runs = new Map<string, FlowRun>()

async function readBody(req: IncomingMessage): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = []; for await (const c of req) chunks.push(c as Buffer)
  const t = Buffer.concat(chunks).toString('utf8'); return t ? (JSON.parse(t) as Record<string, unknown>) : {}
}
const sendJson = (res: ServerResponse, s: number, b: unknown): void => { res.writeHead(s, { 'content-type': 'application/json' }); res.end(JSON.stringify(b)) }

async function main(): Promise<void> {
  const hasKey = Boolean(process.env.DEEPSEEK_API_KEY)
  const server = createServer((req, res) => {
    void (async () => {
      try {
        const url = new URL(req.url ?? '/', `http://${req.headers.host}`)
        if (req.method === 'GET' && url.pathname === '/') { res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' }); res.end(await readFile(UI_HTML, 'utf8')); return }
        if (req.method === 'GET' && url.pathname === '/api/config') { sendJson(res, 200, { hasKey, defaultDir: 'benchmark_samples/caption-quality-mini' }); return }

        if (req.method === 'POST' && url.pathname === '/api/grill/start') {
          const body = await readBody(req)
          const dir = resolve(ROOT, typeof body.dir === 'string' && body.dir ? body.dir : 'benchmark_samples/caption-quality-mini')
          try { computeLabelFacts(dir) } catch (e) { sendJson(res, 400, { error: e instanceof Error ? e.message : String(e) }); return }
          const mock = body.mock === true || !hasKey
          const runId = randomUUID()
          const run: FlowRun = { events: [], subscriber: null, pendingResolve: null, done: false }
          runs.set(runId, run)
          void (async () => {
            try { await runGrillFlow(run, dir, mock); push(run, { type: 'done' }) }
            catch (err) { push(run, { type: 'error', message: err instanceof Error ? err.message : String(err) }) }
            finally { run.done = true; run.subscriber?.end() }
          })()
          sendJson(res, 200, { runId, mock, dir })
          return
        }
        if (req.method === 'GET' && url.pathname === '/api/grill/stream') {
          const run = runs.get(url.searchParams.get('runId') ?? '')
          if (!run) { res.writeHead(404); res.end(); return }
          res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive' })
          for (const e of run.events) res.write(`data: ${JSON.stringify(e)}\n\n`)
          if (run.done) { res.end(); return }
          run.subscriber = res
          req.on('close', () => { if (run.subscriber === res) run.subscriber = null })
          return
        }
        if (req.method === 'POST' && url.pathname === '/api/grill/answer') {
          const body = await readBody(req)
          const run = runs.get(typeof body.runId === 'string' ? body.runId : '')
          const choice = typeof body.choice === 'string' ? body.choice : ''
          if (!run || !choice) { sendJson(res, 400, { error: 'valid runId and choice required' }); return }
          run.pendingResolve?.(choice); sendJson(res, 200, { ok: true }); return
        }
        res.writeHead(404); res.end('not found')
      } catch (err) { sendJson(res, 500, { error: err instanceof Error ? err.message : String(err) }) }
    })()
  })
  server.listen(PORT, '127.0.0.1', () => {
    process.stdout.write(`\n  grilling agent UI  →  http://127.0.0.1:${PORT}\n`)
    process.stdout.write(hasKey ? '  DeepSeek key: loaded (toggle Mock for a free interview; facts + protocol are real)\n\n' : '  no key — MOCK mode (facts + written protocol are still real)\n\n')
  })
}

main().catch((err: unknown) => { process.stderr.write(`\ngrill server failed: ${err instanceof Error ? err.message : String(err)}\n`); process.exitCode = 1 })
