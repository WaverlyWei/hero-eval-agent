/**
 * CLI for the simple model-evaluation agent.
 *
 *   npm run eval -- --caption "a cat on a sofa" --image ./data/example.png
 *   npm run eval -- --caption "..." --image ./x.jpg --defer-prob 0.5
 *   EVAL_DRY_RUN=1 npm run eval -- --caption "..." --image ./x.jpg
 *
 * Loads DEEPSEEK_API_KEY from `.env`, runs one caption-image pair through the
 * evaluation loop, prints the record, and appends it to results/records.jsonl.
 */

import { mkdir, appendFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import process from 'node:process'
import 'dotenv/config'
import { bootEvalContext } from './deepseek.ts'
import { evaluatePair, type RoutingStrategy } from './evaluate.ts'

const HERE = dirname(fileURLToPath(import.meta.url))
const RESULTS = resolve(HERE, '..', 'results', 'records.jsonl')

interface Args {
  caption?: string
  image?: string
  deferProb?: number
  strategy?: RoutingStrategy
  samples?: number
}

function parseArgs(argv: string[]): Args {
  const args: Args = {}
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a === '--caption') args.caption = argv[++i]
    else if (a === '--image') args.image = argv[++i]
    else if (a === '--defer-prob') args.deferProb = Number(argv[++i])
    else if (a === '--strategy') args.strategy = argv[++i] as RoutingStrategy
    else if (a === '--samples') args.samples = Number(argv[++i])
    else if (a === '-h' || a === '--help') args.caption = undefined
  }
  return args
}

function usage(): void {
  process.stdout.write(
    'Usage:\n' +
      '  npm run eval -- --caption "<text>" --image <path> [options]\n\n' +
      'Options:\n' +
      '  --strategy self-consistency|coin   routing strategy (default self-consistency)\n' +
      '  --samples <n>                      AI passes for self-consistency (default 2)\n' +
      '  --defer-prob <0..1>                deferral probability for the coin strategy\n\n' +
      'Env (.env):\n' +
      '  DEEPSEEK_API_KEY   required unless EVAL_DRY_RUN=1\n' +
      '  EVAL_DRY_RUN=1     skip the DeepSeek call, use stub labels\n',
  )
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2))
  if (!args.caption || !args.image) {
    usage()
    process.exitCode = 1
    return
  }

  const dryRun = process.env.EVAL_DRY_RUN === '1'
  const deferProb =
    args.deferProb ??
    (process.env.EVAL_DEFER_PROB ? Number(process.env.EVAL_DEFER_PROB) : 0.5)

  if (!dryRun && !process.env.DEEPSEEK_API_KEY) {
    process.stderr.write(
      'error: DEEPSEEK_API_KEY is not set. Copy .env.example to .env and paste your key,\n' +
        '       or run with EVAL_DRY_RUN=1 to test the pipeline without calling DeepSeek.\n',
    )
    process.exitCode = 1
    return
  }

  const ev = await bootEvalContext()
  try {
    const record = await evaluatePair(
      ev,
      { caption: args.caption, imagePath: resolve(args.image) },
      { deferProb, dryRun, strategy: args.strategy ?? 'self-consistency', samples: args.samples },
    )

    process.stdout.write('\n──────── evaluation record ────────\n')
    process.stdout.write(JSON.stringify(record, null, 2) + '\n')

    await mkdir(dirname(RESULTS), { recursive: true })
    await appendFile(RESULTS, JSON.stringify(record) + '\n')
    process.stdout.write(`\nappended to ${RESULTS}\n`)
  } finally {
    await ev.dispose()
  }
}

main().catch((err: unknown) => {
  process.stderr.write(`\nfailed: ${err instanceof Error ? err.message : String(err)}\n`)
  process.exitCode = 1
})
