/**
 * The HARNESS-NATIVE eval agent.
 *
 * Unlike src/evaluate.ts (where our code orchestrates), here the DeepSeek model
 * runs the harness agent loop and drives the workflow itself by calling our
 * tools. We boot the minimal agent-loop stack:
 *
 *   LlmRuntime + SessionStore + SystemPrompt + ToolRuntime + AgentRegistry
 *   + AgentLoop            → the loop
 *   + FileAttachmentStore  → images for the vision tool
 *   + LlmDeepSeek (or a mock adapter, for offline tests)
 *
 * then register our three eval tools and create one agent. Give it a pair and
 * it decides: label (self-consistency) → judge reliability → maybe ask a human
 * → record.
 */

import { createInterface } from 'node:readline/promises'
import { stdin, stdout } from 'node:process'
import { mkdir, appendFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { Context } from '@deepseek-ai/cordis'
import LlmRuntime, { createUserMessage } from '@deepseek-ai/dsh-llm'
import type { LlmAdapter, TokenUsage } from '@deepseek-ai/dsh-llm'
import SessionStore, { SessionId } from '@deepseek-ai/dsh-session'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import AgentRegistry, { type Agent } from '@deepseek-ai/dsh-agent'
import AgentLoop from '@deepseek-ai/dsh-agent-loop'
import * as LlmDeepSeek from '@deepseek-ai/dsh-llm-deepseek'
import { FileAttachmentStore } from './attachment-store.ts'
import { labelCaptionImage, VISION_MODEL, type Label, type EvalContext } from './deepseek.ts'
import type { EvalRecord } from './evaluate.ts'
import { createEvalTools, type AiOutcome, type EvalToolDeps } from './harness-tools.ts'

const HERE = dirname(fileURLToPath(import.meta.url))
const RESULTS = resolve(HERE, '..', 'results', 'records.jsonl')

/** Orchestrator model: flash supports tool-calling and is cheap; it never sees the image. */
const ORCHESTRATOR_MODEL = 'deepseek-v4-flash'

const PERSONA = [
  'You are a model-evaluation agent. Your job: judge whether an image caption is accurate,',
  'and decide when a human should double-check the AI.',
  '',
  'For each caption-image pair, follow this procedure with your tools:',
  '1. Call `label_caption_image` with the caption and image_path.',
  '2. Inspect the result: if every pass produced the same label AND the reasoning traces are',
  '   consistent, the AI judgment is RELIABLE. If the passes disagree, it is UNRELIABLE.',
  '3. If RELIABLE: call `record_result` with the caption and image_path (no human_label).',
  '4. If UNRELIABLE: call `request_human_label`.',
  '   - If it returns {"available": true, ...}: call `record_result` including that human_label.',
  '   - If it returns {"available": false}: the human budget is exhausted — call `record_result`',
  '     WITHOUT a human_label (your consensus label is recorded as an AI fallback).',
  '',
  'Only involve a human when the passes disagree. Call `record_result` exactly once, last.',
  'When the result is recorded, reply with a one-line summary starting with "DONE:".',
].join('\n')

const LABELS: readonly Label[] = ['match', 'mismatch', 'uncertain']

function consensus(labels: Label[]): Label {
  const counts = new Map<Label, number>()
  for (const l of labels) counts.set(l, (counts.get(l) ?? 0) + 1)
  let best = labels[0], bestN = 0
  for (const l of labels) { const n = counts.get(l)!; if (n > bestN) { best = l; bestN = n } }
  return best
}

/** Real self-consistency labeling via DeepSeek vision. */
async function realLabel(
  ev: EvalContext,
  caption: string,
  imagePath: string,
  passes: number,
  onUsage?: (u: TokenUsage) => void,
): Promise<AiOutcome> {
  const n = Math.max(2, passes)
  const samples: AiOutcome['samples'] = []
  for (let i = 0; i < n; i++) {
    const s = await labelCaptionImage(ev, caption, imagePath, { temperature: 0.8 })
    if (s.usage) onUsage?.(s.usage)
    samples.push({ label: s.label, reason: s.reason, reasoning: s.reasoning })
  }
  const labels = samples.map(s => s.label)
  return { consensusLabel: consensus(labels), agreed: labels.every(l => l === labels[0]), samples }
}

/** Real terminal prompt for a human label. */
async function realAskHuman(caption: string, imagePath: string): Promise<Label> {
  const rl = createInterface({ input: stdin, output: stdout })
  try {
    stdout.write('\n──────── the agent routed this to you ────────\n')
    stdout.write(`  caption: ${caption}\n  image:   ${imagePath}\n`)
    while (true) {
      const a = (await rl.question('  your label [match / mismatch / uncertain]: ')).trim().toLowerCase()
      if ((LABELS as string[]).includes(a)) return a as Label
      stdout.write('  please type exactly: match, mismatch, or uncertain\n')
    }
  } finally {
    rl.close()
  }
}

async function realRecord(record: EvalRecord): Promise<void> {
  await mkdir(dirname(RESULTS), { recursive: true })
  await appendFile(RESULTS, JSON.stringify(record) + '\n')
}

export interface BootAgentOptions {
  /** Orchestrator model (default deepseek-v4-flash). */
  model?: string
  sessionId?: string
  /** Inject a mock adapter + route for offline testing. */
  adapter?: { provider: string; model: string; adapter: LlmAdapter }
  /** Override any tool dependency (tests inject stubs). */
  deps?: Partial<EvalToolDeps>
  /** Called with token usage from each real vision pass (for cost tallying). */
  onUsage?: (u: TokenUsage) => void
}

export interface AgentHarness {
  ctx: Context
  agent: Agent
  runTask: (input: { caption: string; imagePath: string }) => Promise<string[]>
  dispose: () => Promise<void>
}

export async function bootAgent(opts: BootAgentOptions = {}): Promise<AgentHarness> {
  const ctx = new Context()
  await ctx.plugin(LlmRuntime)
  await ctx.plugin(SessionStore)
  await ctx.plugin(SystemPrompt, { persona: PERSONA })
  await ctx.plugin(ToolRuntime)
  await ctx.plugin(AgentRegistry)
  await ctx.plugin(AgentLoop, { agents: [] })
  await ctx.plugin(FileAttachmentStore)

  let provider = 'deepseek-official'
  let model = opts.model ?? ORCHESTRATOR_MODEL
  if (opts.adapter) {
    ctx.llm.registerAdapter([opts.adapter.provider], opts.adapter.adapter)
    provider = opts.adapter.provider
    model = opts.adapter.model
  } else {
    await ctx.plugin(LlmDeepSeek, {})
  }

  const ev: EvalContext = { ctx, attachments: ctx.attachments as FileAttachmentStore, dispose: async () => {} }
  const deps: EvalToolDeps = {
    label: opts.deps?.label ?? ((c, p, n) => realLabel(ev, c, p, n, opts.onUsage)),
    askHuman: opts.deps?.askHuman ?? realAskHuman,
    record: opts.deps?.record ?? realRecord,
  }
  for (const tool of createEvalTools(deps)) ctx.tools.register(tool)

  const agent = ctx.agentLoop.create(SessionId(opts.sessionId ?? `eval-${Date.now()}`), { provider, model })
  return {
    ctx,
    agent,
    runTask: input => runTask(ctx, agent, input),
    dispose: () => ctx.fiber.dispose(),
  }
}

function waitForIdle(ctx: Context, agent: Agent): Promise<void> {
  return new Promise((resolve) => {
    const dispose = ctx.on('agent/status', ({ agent: subject, status }) => {
      if (subject === agent && status === 'idle') { dispose(); resolve() }
    })
  })
}

interface AssistantBlock { type: string; text?: string; name?: string; arguments?: string }

/** Drive one evaluation and return a readable transcript of the agent's steps. */
async function runTask(ctx: Context, agent: Agent, input: { caption: string; imagePath: string }): Promise<string[]> {
  const task = `Evaluate this caption-image pair.\ncaption: ${input.caption}\nimage_path: ${input.imagePath}`
  const idle = waitForIdle(ctx, agent)
  agent.followup(createUserMessage({ content: [{ type: 'text', text: task }], source: { kind: 'user' } }))
  await idle

  const lines: string[] = []
  for (const event of agent.session.events as Iterable<{ type: string; data?: unknown }>) {
    if (event.type !== 'assistant/message') continue
    const content = (event.data as { message?: { content?: AssistantBlock[] } } | undefined)?.message?.content ?? []
    for (const block of content) {
      if (block.type === 'text' && block.text?.trim()) lines.push(`💬 ${block.text.trim()}`)
      else if (block.type === 'tool-call') lines.push(`🔧 ${block.name}(${block.arguments ?? ''})`)
    }
  }
  return lines
}
