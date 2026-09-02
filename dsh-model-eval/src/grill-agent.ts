/**
 * The GRILLING agent (Step 2) on the harness agent loop.
 *
 * After the prep step produces a dataset (image-text pairs + silverLabel + humanLabel),
 * this agent interviews the user — one question at a time, with options and a
 * recommended answer, grounded in real facts — so they precisely understand the
 * DATA and the evaluation PROTOCOL. It writes the result to PROTOCOL.md.
 *
 * Method borrowed from mattpocock's grill-with-docs (grilling + domain-modeling):
 * compute facts yourself, ask one grounded question at a time, challenge fuzzy
 * language, stress-test with concrete examples, capture decisions in writing.
 */

import { Context } from '@deepseek-ai/cordis'
import LlmRuntime, { createUserMessage } from '@deepseek-ai/dsh-llm'
import type { LlmAdapter } from '@deepseek-ai/dsh-llm'
import SessionStore, { SessionId } from '@deepseek-ai/dsh-session'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import AgentRegistry, { type Agent } from '@deepseek-ai/dsh-agent'
import AgentLoop from '@deepseek-ai/dsh-agent-loop'
import * as LlmDeepSeek from '@deepseek-ai/dsh-llm-deepseek'
import { createGrillTools, type GrillDeps } from './grill-tools.ts'

const ORCHESTRATOR_MODEL = 'deepseek-v4-flash'

const PERSONA = [
  'You are an interviewer who helps the user UNDERSTAND their evaluation dataset and what they want to estimate,',
  'before any method is chosen. Interview them one question at a time; by the end they should clearly see their',
  'data\'s structure and the estimation challenge. Then write PROTOCOL.md ("Evaluation Notes") capturing it.',
  '',
  'Rules:',
  '- FIRST call `analyze_labels` for the facts. Never ask the user to look up something you can compute.',
  '- In your FIRST message, tell the user up front: "I\'ll ask you 6–8 short questions (you can wrap up any time)."',
  '- Ask BETWEEN 6 AND 8 questions total — no more than 8.',
  '- Ask ONE question per turn with `ask_user_question` (numbered, short title, 2–4 options, recommended FIRST,',
  '  each with a one-line description). ALWAYS include a final option exactly "✓ I\'ve answered enough — wrap up now"',
  '  so the user can END the interview at any point.',
  '- Help them understand, in order: 1) what model-performance number they ultimately want to estimate;',
  '  2) whether the plentiful "silver" labels come from MULTIPLE labelers of varying reliability, or one source;',
  '  3) the role of the scarce "gold" labels (a trusted reference); 4) whether the bigger concern is bias (noisy',
  '  silver) or precision (too little gold); 5) whether items carry extra FEATURES / covariates; 6) whether there',
  '  are labels from PRIOR evaluation rounds.',
  '- IMPORTANT: do NOT name, promote, or hint at any specific estimation method, framework, or acronym. Just help',
  '  the user understand their data and the challenge — the method is chosen and explained later.',
  '- If the user picks "wrap up now" (or the essentials are covered), STOP and call `write_protocol`.',
  '',
  '`write_protocol` PROTOCOL.md: a "Glossary" (silver vs gold) and a "What we understand" section (the answers',
  'above), plus the dataset facts. Then reply one line starting "DONE:".',
].join('\n')

export interface BootGrillOptions {
  model?: string
  sessionId?: string
  adapter?: { provider: string; model: string; adapter: LlmAdapter }
  deps: GrillDeps
}

export interface GrillAgentHarness {
  ctx: Context
  agent: Agent
  runTask: (dir: string) => Promise<void>
  dispose: () => Promise<void>
}

export async function bootGrillAgent(opts: BootGrillOptions): Promise<GrillAgentHarness> {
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

  const { tools } = createGrillTools(opts.deps)
  for (const tool of tools) ctx.tools.register(tool)

  const agent = ctx.agentLoop.create(SessionId(opts.sessionId ?? `grill-${Date.now()}`), { provider, model })
  return { ctx, agent, runTask: (dir: string) => runTask(ctx, agent, dir), dispose: () => ctx.fiber.dispose() }
}

function waitForIdle(ctx: Context, agent: Agent): Promise<void> {
  return new Promise((resolve) => {
    const dispose = ctx.on('agent/status', ({ agent: subject, status }) => {
      if (subject === agent && status === 'idle') { dispose(); resolve() }
    })
  })
}

async function runTask(ctx: Context, agent: Agent, dir: string): Promise<void> {
  const task = `Interview me about my prepared dataset so we lock down the data meaning and the evaluation protocol. Dataset dir: ${dir}\nAnalyze the labels first, then ask me one question at a time, then write PROTOCOL.md.`
  const idle = waitForIdle(ctx, agent)
  agent.followup(createUserMessage({ content: [{ type: 'text', text: task }], source: { kind: 'user' } }))
  await idle
}
