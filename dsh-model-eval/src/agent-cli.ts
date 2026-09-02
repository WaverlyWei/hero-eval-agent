/**
 * CLI for the HARNESS-NATIVE agent (the DeepSeek model orchestrates the tools).
 *
 *   npm run agent -- --caption "a QR code on a white background" --image data/example.png
 *
 * Needs DEEPSEEK_API_KEY (and account balance): the orchestrator IS the model,
 * so there is no dry-run here. To exercise the loop offline, use `npm run test:agent`.
 */

import 'dotenv/config'
import { resolve } from 'node:path'
import process from 'node:process'
import { bootAgent } from './agent.ts'

function arg(name: string): string | undefined {
  const i = process.argv.indexOf(name)
  return i !== -1 ? process.argv[i + 1] : undefined
}

async function main(): Promise<void> {
  const caption = arg('--caption')
  const image = arg('--image')
  if (!caption || !image) {
    process.stdout.write('Usage: npm run agent -- --caption "<text>" --image <path>\n')
    process.exitCode = 1
    return
  }
  if (!process.env.DEEPSEEK_API_KEY) {
    process.stderr.write(
      'error: DEEPSEEK_API_KEY is not set (the agent orchestrator is the model, so this needs a real key + balance).\n'
        + '       To see the loop run offline, use: npm run test:agent\n',
    )
    process.exitCode = 1
    return
  }

  const h = await bootAgent()
  try {
    process.stdout.write('\nagent working…\n\n')
    const transcript = await h.runTask({ caption, imagePath: resolve(image) })
    for (const line of transcript) process.stdout.write(line + '\n')
    process.stdout.write('\n(record appended to results/records.jsonl)\n')
  } finally {
    await h.dispose()
  }
}

main().catch((err: unknown) => {
  process.stderr.write(`\nfailed: ${err instanceof Error ? err.message : String(err)}\n`)
  process.exitCode = 1
})
