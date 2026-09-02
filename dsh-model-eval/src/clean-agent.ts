/**
 * The INTERACTIVE cleaning agent — the harness agent loop, driven by DeepSeek,
 * that cleans a benchmark folder while asking the USER the judgment calls.
 *
 * Same minimal agent-loop stack as src/agent.ts, but with the cleaning tools and
 * a persona that requires the model to confirm the columns and the missing-caption
 * policy with the user before writing. No attachment store — cleaning reshapes
 * metadata and never looks at image pixels.
 */

import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import LlmRuntime, { createUserMessage } from '@deepseek-ai/dsh-llm'
import type { LlmAdapter } from '@deepseek-ai/dsh-llm'
import SessionStore, { SessionId } from '@deepseek-ai/dsh-session'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import AgentRegistry, { type Agent } from '@deepseek-ai/dsh-agent'
import AgentLoop from '@deepseek-ai/dsh-agent-loop'
import * as LlmDeepSeek from '@deepseek-ai/dsh-llm-deepseek'
import { createCleanTools, type CleanAgentDeps } from './clean-tools.ts'
import { renderSummary, renderCsv, type CleanReport } from './clean.ts'

const ORCHESTRATOR_MODEL = 'deepseek-v4-flash'

const PERSONA = [
  'You are a benchmark data-cleaning agent. The benchmark already contains, for each image-text pair,',
  'a MODEL/LM label and a HUMAN label saying how well the text describes the image. Your job: normalize',
  'the folder into a clean dataset that carries BOTH labels — letting the USER confirm the mapping.',
  'Never decide the columns silently.',
  '',
  'Procedure (use your tools):',
  '1. Call `analyze_benchmark` with the given dir to see the images and candidate columns.',
  '2. `ask_user_decision` "Which column is the image?" — options = the columns, detected image FIRST.',
  '3. `ask_user_decision` "Which column is the caption (the text)?" — detected text FIRST.',
  '4. `ask_user_decision` "Which column is the MODEL (silver) label — the LM\'s rating of the match?"',
  '   — options = the columns, detected silver FIRST.',
  '5. `ask_user_decision` "Which column is the HUMAN label?" — options = the columns, detected human FIRST.',
  '6. `ask_user_decision` "Some images may have no caption. Keep them (flagged) or drop them?"',
  '   options ["Keep & flag", "Drop"].',
  '7. Call `write_cleaned_dataset` with dir, image_col, text_col, silver_col, human_col (the user\'s choices),',
  '   and drop_missing_caption = true only if the user chose "Drop".',
  '8. Reply with a one-line summary starting "DONE:".',
  '',
  'Always ask all five questions before writing. Pass the user\'s exact chosen strings.',
].join('\n')

/** Persist a report to <dir>/cleaned/ (jsonl + csv + summary). */
export function persistToDir(outputDir: string) {
  return async (report: CleanReport): Promise<{ output: string }> => {
    mkdirSync(outputDir, { recursive: true })
    const jsonl = join(outputDir, 'dataset.jsonl')
    writeFileSync(jsonl, report.records.map(r => JSON.stringify(r)).join('\n') + '\n')
    writeFileSync(join(outputDir, 'dataset.csv'), renderCsv(report.records))
    writeFileSync(join(outputDir, 'summary.md'), renderSummary(report))
    return { output: jsonl }
  }
}

export interface BootCleanOptions {
  model?: string
  sessionId?: string
  adapter?: { provider: string; model: string; adapter: LlmAdapter }
  deps: CleanAgentDeps
}

export interface CleanAgentHarness {
  ctx: Context
  agent: Agent
  runTask: (dir: string) => Promise<void>
  dispose: () => Promise<void>
}

export async function bootCleanAgent(opts: BootCleanOptions): Promise<CleanAgentHarness> {
  const ctx = new Context()
  await ctx.plugin(LlmRuntime)
  await ctx.plugin(SessionStore)
  await ctx.plugin(SystemPrompt, { persona: PERSONA })
  await ctx.plugin(ToolRuntime)
  await ctx.plugin(AgentRegistry)
  await ctx.plugin(AgentLoop, { agents: [] })

  let provider = 'deepseek-official'
  let model = opts.model ?? ORCHESTRATOR_MODEL
  if (opts.adapter) {
    ctx.llm.registerAdapter([opts.adapter.provider], opts.adapter.adapter)
    provider = opts.adapter.provider
    model = opts.adapter.model
  } else {
    await ctx.plugin(LlmDeepSeek, {})
  }

  for (const tool of createCleanTools(opts.deps)) ctx.tools.register(tool)

  const agent = ctx.agentLoop.create(SessionId(opts.sessionId ?? `clean-${Date.now()}`), { provider, model })
  return {
    ctx,
    agent,
    runTask: (dir: string) => runTask(ctx, agent, dir),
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

async function runTask(ctx: Context, agent: Agent, dir: string): Promise<void> {
  const task = `Clean the benchmark dataset in this folder: ${dir}\nAnalyze it, ask me the decisions, then write the cleaned dataset.`
  const idle = waitForIdle(ctx, agent)
  agent.followup(createUserMessage({ content: [{ type: 'text', text: task }], source: { kind: 'user' } }))
  await idle
}
