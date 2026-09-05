/**
 * The OVERALL agent workflow: Step 1 (data preparation) → Step 2 (grilling),
 * chained in one run. Upload a dataset (zip or folder); the prep agent inspects,
 * reports, and extracts it, then the grilling agent interviews you and writes
 * PROTOCOL.md — all in one continuous session.
 *
 *   npm run workflow      opens http://localhost:5179, or the next free port
 *
 * Both steps are their own harness agent loops (src/flows.ts); this server just
 * sequences them and streams everything to one page.
 */

import { createServer } from 'node:http'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { spawn } from 'node:child_process'
import { readFile, mkdir, writeFile, readdir } from 'node:fs/promises'
import { existsSync } from 'node:fs'
import { dirname, resolve, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { randomUUID } from 'node:crypto'
import process from 'node:process'
import 'dotenv/config'
import { inspectDataset, unzipTo } from './inspect.ts'
import { type FlowRun, push, gate, runPrepFlow, runGrillFlow, runHeroFlow, hasOidData } from './flows.ts'
import { oidExamples } from './oid-adapter.ts'

const HERE = dirname(fileURLToPath(import.meta.url))
const ROOT = resolve(HERE, '..')
const DATASETS = resolve(ROOT, 'datasets')
const UI_HTML = resolve(HERE, 'workflow-ui.html')
const PORT = Number(process.env.PORT ?? 5179)
const HOST = process.env.HOST ?? (process.env.PORT ? '0.0.0.0' : '127.0.0.1')
const HAS_EXPLICIT_PORT = Boolean(process.env.PORT)
const MAX_LOCAL_PORT_ATTEMPTS = 20

/** Validation runs on our provided benchmark — prefer the real OID data if present, else the mini sample. */
function detectDefaultDir(): string {
  const candidates = [
    resolve(ROOT, '..', 'benchmark data', 'OID-rated-image-caption_v2_oid.rated-image-captions.v2'),
    resolve(ROOT, 'benchmark data', 'OID-rated-image-caption_v2_oid.rated-image-captions.v2'),
    resolve(ROOT, 'datasets', 'oid-rated-captions'),
  ]
  for (const d of candidates) if (existsSync(join(d, 'OID-rated-image-captions.v2.train.tsv'))) return d
  return resolve(ROOT, 'benchmark_samples/caption-quality-mini')
}
const DEFAULT_DIR = detectDefaultDir()

const runs = new Map<string, FlowRun>()

async function readBody(req: IncomingMessage): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = []; for await (const c of req) chunks.push(c as Buffer)
  const t = Buffer.concat(chunks).toString('utf8'); return t ? (JSON.parse(t) as Record<string, unknown>) : {}
}
const sendJson = (res: ServerResponse, s: number, b: unknown): void => { res.writeHead(s, { 'content-type': 'application/json' }); res.end(JSON.stringify(b)) }
const pastedApiKey = (body: Record<string, unknown>): string | undefined => {
  const key = typeof body.apiKey === 'string' ? body.apiKey.trim() : ''
  return key ? key : undefined
}
const shouldOpenBrowser = (): boolean => {
  const optOut = (process.env.HERO_NO_OPEN ?? process.env.NO_OPEN ?? '').toLowerCase()
  return !process.env.CI && optOut !== '1' && optOut !== 'true'
}
const openBrowser = (url: string): void => {
  if (!shouldOpenBrowser()) return
  const command = process.platform === 'darwin' ? 'open' : process.platform === 'win32' ? 'cmd' : 'xdg-open'
  const args = process.platform === 'win32' ? ['/c', 'start', '', url] : [url]
  const child = spawn(command, args, { detached: true, stdio: 'ignore' })
  child.on('error', () => process.stdout.write(`  open manually: ${url}\n`))
  child.unref()
}
const publicHost = (host: string): string => (host === '0.0.0.0' || host === '::' ? 'localhost' : host)
const isListenError = (err: unknown): err is NodeJS.ErrnoException => err instanceof Error && 'code' in err
const announceServer = (port: number, hasKey: boolean): void => {
  const url = `http://${publicHost(HOST)}:${port}`
  process.stdout.write(`\n  eval-agent workflow UI  ->  ${url}\n`)
  process.stdout.write(hasKey ? '  DeepSeek key: loaded (paste another on the landing page to override, or use Mock)\n\n' : '  paste a DeepSeek key on the landing page, or use Mock for a free run\n\n')
  openBrowser(url)
}
const listenWithLocalFallback = (server: ReturnType<typeof createServer>, hasKey: boolean): void => {
  let port = PORT
  const lastPort = HAS_EXPLICIT_PORT ? PORT : PORT + MAX_LOCAL_PORT_ATTEMPTS
  const tryListen = (): void => {
    const onListening = (): void => {
      server.off('error', onError)
      announceServer(port, hasKey)
    }
    const onError = (err: NodeJS.ErrnoException): void => {
      server.off('listening', onListening)
      if (isListenError(err) && err.code === 'EADDRINUSE' && !HAS_EXPLICIT_PORT && port < lastPort) {
        const nextPort = port + 1
        process.stdout.write(`\n  port ${port} is already in use; trying ${nextPort}...\n`)
        port = nextPort
        setTimeout(tryListen, 50)
        return
      }
      process.stderr.write(`\nworkflow server failed: ${err.message}\n`)
      if (isListenError(err) && err.code === 'EADDRINUSE') {
        process.stderr.write('Another workflow server is already running, or a different app is using this port. Close it or run with PORT=5181 npm run workflow.\n')
      }
      process.exitCode = 1
    }
    server.once('error', onError)
    server.once('listening', onListening)
    server.listen(port, HOST)
  }
  tryListen()
}

async function resolveRoot(dir: string): Promise<string> {
  try {
    const entries = (await readdir(dir, { withFileTypes: true })).filter(e => !e.name.startsWith('.') && e.name !== '__MACOSX')
    if (entries.length === 1 && entries[0].isDirectory()) return join(dir, entries[0].name)
  } catch { /* ignore */ }
  return dir
}

async function runWorkflow(run: FlowRun, dir: string, mock: boolean, mode: 'validation' | 'deployment', costPerHuman?: number, costPerAi?: number): Promise<void> {
  push(run, { type: 'phase', step: 1, label: 'Step 1 · Data preparation' })
  const extracted = await runPrepFlow(run, dir, mock)
  if (!extracted) {
    push(run, { type: 'note', text: 'No dataset was extracted, so there is nothing to grill about yet. Re-run and choose to extract.' })
    return
  }

  // After Step 1: show real examples + re-explain the estimand for THIS dataset.
  if (hasOidData(dir)) {
    try { push(run, { type: 'examples', ...oidExamples(dir, 9) }) } catch { /* thumbnails optional */ }
  }
  push(run, { type: 'estimand-explain', mode })

  // Gate 1 — proceed to grilling?
  if (!(await gate(run, 'Step 1 complete — your dataset is ready. Continue to Step 2 (Grilling)?', 'Proceed to Step 2 ▸'))) {
    push(run, { type: 'note', text: 'Stopped after Step 1. Your cleaned dataset is saved.' })
    return
  }

  push(run, { type: 'phase', step: 2, label: 'Step 2 · Grilling — understand the data & protocol' })
  await runGrillFlow(run, dir, mock)

  // Gate 2 — proceed to HERO?
  if (!(await gate(run, 'Step 2 complete — your protocol is written. Continue to Step 3 (HERO estimate)?', 'Proceed to Step 3 ▸'))) {
    push(run, { type: 'note', text: 'Stopped after Step 2. Your dataset and protocol are saved.' })
    return
  }

  push(run, { type: 'phase', step: 3, label: 'Step 3 · HERO — estimate with a confidence interval' })
  if (!hasOidData(dir)) push(run, { type: 'note', text: 'No OID caption splits in this folder, so HERO runs on a dataset shaped like yours (a demo). Point the workflow at the OID Rated Image Captions v2 folder to estimate your real models.' })
  await runHeroFlow(run, mock, dir, mode, costPerHuman, costPerAi)
}

async function main(): Promise<void> {
  const hasKey = Boolean(process.env.DEEPSEEK_API_KEY)
  const server = createServer((req, res) => {
    void (async () => {
      try {
        const url = new URL(req.url ?? '/', `http://${req.headers.host}`)
        if (req.method === 'GET' && url.pathname === '/') { res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' }); res.end(await readFile(UI_HTML, 'utf8')); return }
        if (req.method === 'GET' && url.pathname === '/api/config') { sendJson(res, 200, { hasKey, defaultDir: DEFAULT_DIR }); return }

        if (req.method === 'POST' && url.pathname === '/api/flow/start') {
          const body = await readBody(req)
          const mode: 'validation' | 'deployment' = body.mode === 'deployment' ? 'deployment' : 'validation'
          let dir: string
          try {
            if (typeof body.zipBase64 === 'string' && body.zipBase64) {
              const id = randomUUID()
              await mkdir(DATASETS, { recursive: true })
              const zipPath = join(DATASETS, `${id}.zip`)
              await writeFile(zipPath, Buffer.from(body.zipBase64, 'base64'))
              dir = await resolveRoot(unzipTo(zipPath, join(DATASETS, id)))
            } else if (body.useDefault === true) {
              if (mode === 'deployment') { sendJson(res, 400, { error: 'repository data is only available in validation mode' }); return }
              dir = DEFAULT_DIR
            } else dir = resolve(ROOT, typeof body.dir === 'string' && body.dir ? body.dir : 'benchmark_samples/caption-quality-mini')
          } catch (e) { sendJson(res, 400, { error: e instanceof Error ? e.message : String(e) }); return }

          try { inspectDataset(dir) } catch (e) { sendJson(res, 400, { error: e instanceof Error ? e.message : String(e) }); return }
          const apiKey = pastedApiKey(body)
          const mock = body.mock === true || !(process.env.DEEPSEEK_API_KEY || apiKey)
          const costPerHuman = typeof body.costPerHuman === 'number' && body.costPerHuman > 0 ? body.costPerHuman : undefined
          const costPerAi = typeof body.costPerAi === 'number' && body.costPerAi > 0 ? body.costPerAi : undefined
          const runId = randomUUID()
          const run: FlowRun = { events: [], subscriber: null, pendingResolve: null, done: false }
          runs.set(runId, run)
          void (async () => {
            const previousKey = process.env.DEEPSEEK_API_KEY
            const usingPastedKey = !mock && Boolean(apiKey)
            try {
              // Keep pasted keys in memory only, scoped to this local workflow run.
              if (usingPastedKey && apiKey) process.env.DEEPSEEK_API_KEY = apiKey
              await runWorkflow(run, dir, mock, mode, costPerHuman, costPerAi); push(run, { type: 'done' })
            }
            catch (err) { push(run, { type: 'error', message: err instanceof Error ? err.message : String(err) }) }
            finally {
              if (usingPastedKey) {
                if (previousKey) process.env.DEEPSEEK_API_KEY = previousKey
                else delete process.env.DEEPSEEK_API_KEY
              }
              run.done = true; run.subscriber?.end()
            }
          })()
          sendJson(res, 200, { runId, mock, dir })
          return
        }
        if (req.method === 'GET' && url.pathname === '/api/flow/stream') {
          const run = runs.get(url.searchParams.get('runId') ?? '')
          if (!run) { res.writeHead(404); res.end(); return }
          res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive' })
          for (const e of run.events) res.write(`data: ${JSON.stringify(e)}\n\n`)
          if (run.done) { res.end(); return }
          run.subscriber = res
          req.on('close', () => { if (run.subscriber === res) run.subscriber = null })
          return
        }
        if (req.method === 'POST' && url.pathname === '/api/flow/answer') {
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
  listenWithLocalFallback(server, hasKey)
}

main().catch((err: unknown) => { process.stderr.write(`\nworkflow server failed: ${err instanceof Error ? err.message : String(err)}\n`); process.exitCode = 1 })
