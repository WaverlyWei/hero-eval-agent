/**
 * Web UI for Step 3 — the HERO reveal. The agent explains HERO, runs it, and
 * reports µ̂ with a confidence interval versus the biased majority-vote baseline.
 *
 *   npm run hero        then open http://127.0.0.1:5180
 */

import { createServer } from 'node:http'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { readFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { randomUUID } from 'node:crypto'
import process from 'node:process'
import 'dotenv/config'
import { type FlowRun, push, runHeroFlow } from './flows.ts'

const HERE = dirname(fileURLToPath(import.meta.url))
const UI_HTML = resolve(HERE, 'hero-ui.html')
const PORT = Number(process.env.PORT ?? 5180)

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
        if (req.method === 'GET' && url.pathname === '/api/config') { sendJson(res, 200, { hasKey }); return }
        if (req.method === 'POST' && url.pathname === '/api/hero/start') {
          const body = await readBody(req)
          const mock = body.mock === true || !hasKey
          const runId = randomUUID()
          const run: FlowRun = { events: [], subscriber: null, pendingResolve: null, done: false }
          runs.set(runId, run)
          void (async () => {
            try { await runHeroFlow(run, mock); push(run, { type: 'done' }) }
            catch (err) { push(run, { type: 'error', message: err instanceof Error ? err.message : String(err) }) }
            finally { run.done = true; run.subscriber?.end() }
          })()
          sendJson(res, 200, { runId, mock })
          return
        }
        if (req.method === 'GET' && url.pathname === '/api/hero/stream') {
          const run = runs.get(url.searchParams.get('runId') ?? '')
          if (!run) { res.writeHead(404); res.end(); return }
          res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive' })
          for (const e of run.events) res.write(`data: ${JSON.stringify(e)}\n\n`)
          if (run.done) { res.end(); return }
          run.subscriber = res
          req.on('close', () => { if (run.subscriber === res) run.subscriber = null })
          return
        }
        res.writeHead(404); res.end('not found')
      } catch (err) { sendJson(res, 500, { error: err instanceof Error ? err.message : String(err) }) }
    })()
  })
  server.listen(PORT, '127.0.0.1', () => {
    process.stdout.write(`\n  HERO evaluation UI  →  http://127.0.0.1:${PORT}\n`)
    process.stdout.write(hasKey ? '  DeepSeek key: loaded (toggle Mock for a free run; the HERO computation is always real)\n\n' : '  no key — MOCK narration; the HERO estimate is always computed for real\n\n')
  })
}

main().catch((err: unknown) => { process.stderr.write(`\nhero server failed: ${err instanceof Error ? err.message : String(err)}\n`); process.exitCode = 1 })
