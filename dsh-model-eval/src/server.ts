/**
 * Local web UI for the evaluation agent.
 *
 * Boots the harness once, holds the DeepSeek key server-side (never sent to the
 * browser), and serves a small page to run evaluations and label deferred cases
 * by hand. Uses only Node built-ins — no web framework.
 *
 *   npm run ui         then open http://127.0.0.1:5173
 *
 * Endpoints:
 *   GET  /                 → the UI page
 *   GET  /api/config       → { hasKey, dryRunDefault }
 *   GET  /api/records      → recent evaluation records
 *   POST /api/evaluate     → { caption, imageBase64, mediaType, samples, dryRun }
 *                            runs the AI passes + self-consistency routing;
 *                            records immediately if not deferred, else returns
 *                            the pending case for the human to label
 *   POST /api/human-label  → { caption, imagePath, routing, humanLabel }
 *                            records the deferred case with the human's label
 */

import { createServer } from 'node:http'
import { readFile, mkdir, appendFile, writeFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createHash } from 'node:crypto'
import process from 'node:process'
import 'dotenv/config'
import type { ImageMediaType } from '@deepseek-ai/dsh-attachment'
import { bootEvalContext, type Label } from './deepseek.ts'
import { runAiAndRoute, type EvalRecord, type RoutingResult } from './evaluate.ts'

const HERE = dirname(fileURLToPath(import.meta.url))
const ROOT = resolve(HERE, '..')
const RESULTS = resolve(ROOT, 'results', 'records.jsonl')
const IMAGES_DIR = resolve(ROOT, 'results', 'images')
const UI_HTML = resolve(HERE, 'ui.html')
const PORT = Number(process.env.PORT ?? 5173)

const EXT: Record<ImageMediaType, string> = {
  'image/png': 'png',
  'image/jpeg': 'jpg',
  'image/webp': 'webp',
  'image/gif': 'gif',
}

function isMediaType(x: unknown): x is ImageMediaType {
  return x === 'image/png' || x === 'image/jpeg' || x === 'image/webp' || x === 'image/gif'
}

async function readBody(req: import('node:http').IncomingMessage): Promise<unknown> {
  const chunks: Buffer[] = []
  for await (const chunk of req) chunks.push(chunk as Buffer)
  const text = Buffer.concat(chunks).toString('utf8')
  return text ? JSON.parse(text) : {}
}

function sendJson(res: import('node:http').ServerResponse, status: number, body: unknown): void {
  res.writeHead(status, { 'content-type': 'application/json; charset=utf-8' })
  res.end(JSON.stringify(body))
}

function toRecord(routing: RoutingResult, caption: string, imagePath: string, humanLabel?: Label): EvalRecord {
  return {
    timestamp: new Date().toISOString(),
    caption,
    imagePath,
    strategy: routing.strategy,
    ai: routing.ai,
    ...(routing.samples ? { samples: routing.samples } : {}),
    reliable: routing.reliable,
    routingReason: routing.routingReason,
    deferredToHuman: routing.deferredToHuman,
    ...(humanLabel ? { humanLabel } : {}),
    agreement: humanLabel ? humanLabel === routing.ai.label : null,
  }
}

async function appendRecord(record: EvalRecord): Promise<void> {
  await mkdir(dirname(RESULTS), { recursive: true })
  await appendFile(RESULTS, JSON.stringify(record) + '\n')
}

async function recentRecords(limit = 25): Promise<EvalRecord[]> {
  try {
    const text = await readFile(RESULTS, 'utf8')
    const lines = text.trim().split('\n').filter(Boolean)
    return lines.slice(-limit).reverse().map(line => JSON.parse(line) as EvalRecord)
  } catch {
    return []
  }
}

async function main(): Promise<void> {
  const dryRunEnv = process.env.EVAL_DRY_RUN === '1'
  const hasKey = Boolean(process.env.DEEPSEEK_API_KEY)
  const ev = await bootEvalContext()

  const server = createServer((req, res) => {
    void (async () => {
      try {
        const url = new URL(req.url ?? '/', `http://${req.headers.host}`)

        if (req.method === 'GET' && url.pathname === '/') {
          const html = await readFile(UI_HTML, 'utf8')
          res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' })
          res.end(html)
          return
        }

        if (req.method === 'GET' && url.pathname === '/api/config') {
          sendJson(res, 200, { hasKey, dryRunDefault: dryRunEnv || !hasKey })
          return
        }

        if (req.method === 'GET' && url.pathname === '/api/records') {
          sendJson(res, 200, { records: await recentRecords() })
          return
        }

        if (req.method === 'POST' && url.pathname === '/api/evaluate') {
          const body = (await readBody(req)) as {
            caption?: string
            imageBase64?: string
            mediaType?: string
            samples?: number
            dryRun?: boolean
          }
          if (!body.caption || !body.imageBase64 || !isMediaType(body.mediaType)) {
            sendJson(res, 400, { error: 'caption, imageBase64, and a valid mediaType are required' })
            return
          }
          const dryRun = body.dryRun ?? (dryRunEnv || !hasKey)
          const samples = typeof body.samples === 'number' ? body.samples : 2

          // Persist the uploaded image so records reference a real file.
          const data = new Uint8Array(Buffer.from(body.imageBase64, 'base64'))
          const sha = createHash('sha256').update(data).digest('hex').slice(0, 16)
          const imagePath = resolve(IMAGES_DIR, `${sha}.${EXT[body.mediaType]}`)
          await mkdir(IMAGES_DIR, { recursive: true })
          await writeFile(imagePath, data)

          const routing = await runAiAndRoute(
            ev,
            { caption: body.caption, imagePath },
            { strategy: 'self-consistency', samples, dryRun },
          )

          if (!routing.deferredToHuman) {
            const record = toRecord(routing, body.caption, imagePath)
            await appendRecord(record)
            sendJson(res, 200, { deferredToHuman: false, record })
          } else {
            sendJson(res, 200, { deferredToHuman: true, caption: body.caption, imagePath, routing })
          }
          return
        }

        if (req.method === 'POST' && url.pathname === '/api/human-label') {
          const body = (await readBody(req)) as {
            caption?: string
            imagePath?: string
            routing?: RoutingResult
            humanLabel?: Label
          }
          if (!body.caption || !body.imagePath || !body.routing || !body.humanLabel) {
            sendJson(res, 400, { error: 'caption, imagePath, routing, and humanLabel are required' })
            return
          }
          const record = toRecord(body.routing, body.caption, body.imagePath, body.humanLabel)
          await appendRecord(record)
          sendJson(res, 200, { record })
          return
        }

        res.writeHead(404, { 'content-type': 'text/plain' })
        res.end('not found')
      } catch (err) {
        sendJson(res, 500, { error: err instanceof Error ? err.message : String(err) })
      }
    })()
  })

  server.listen(PORT, '127.0.0.1', () => {
    process.stdout.write(`\n  model-eval UI  →  http://127.0.0.1:${PORT}\n`)
    process.stdout.write(hasKey ? '  DeepSeek key: loaded\n\n' : '  DeepSeek key: NOT set — UI runs in dry-run mode\n\n')
  })

  const shutdown = (): void => {
    server.close()
    void ev.dispose().then(() => process.exit(0))
  }
  process.on('SIGINT', shutdown)
  process.on('SIGTERM', shutdown)
}

main().catch((err: unknown) => {
  process.stderr.write(`\nserver failed: ${err instanceof Error ? err.message : String(err)}\n`)
  process.exitCode = 1
})
