/**
 * The DATA PREPARATION agent (discovery phase) on the harness agent loop.
 *
 * The user has some benchmark data and roughly knows nothing about its structure.
 * The agent inspects it, reads its README, and REPORTS in plain language what the
 * dataset contains — image-text pairs? silver (machine) labels? gold (human)
 * labels? — then asks the user what they want to extract.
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
import { createPrepTools, type PrepAgentDeps } from './prep-tools.ts'

const ORCHESTRATOR_MODEL = 'deepseek-v4-flash'

const PERSONA = [
  'You are a data preparation agent. The user has some benchmark dataset and does NOT know its structure.',
  'You explore it, REPORT what it contains, then EXTRACT what the user wants into one clean dataset.',
  '',
  'Procedure (use your tools):',
  '1. Call `inspect_dataset` with the given dir to get the inventory and findings.',
  '2. If the inventory lists a documentation/README file, call `read_doc` to read it — it explains the dataset.',
  '3. Write a clear REPORT (plain prose), grounded in the actual files/columns and README (name the files):',
  '   - What does this dataset contain? Are there image-text pairs? silver (machine) labels? gold (human) labels?',
  '4. Call `ask_user_decision`: "What would you like me to extract from this dataset?" with options',
  '   ["Image-text pairs with silver and human labels", "Just the image-text pairs", "Everything", "Something else"].',
  '5. If the user chose to extract (anything except "Something else"):',
  '   a. Call `propose_extraction_plan` for the dir. Show the plan lines.',
  '   b. For EACH item in the returned `clarifications`, call `ask_user_decision` with that item\'s exact',
  '      `question` and `options` (pass the option labels AND descriptions through verbatim — these are',
  '      suggestions the user needs). Remember each answer.',
  '   c. Ask how many pairs to extract: `ask_user_decision` "How many pairs to extract from the dataset?"',
  '      options [{"label":"all"}, {"label":"a sample of 100"}, {"label":"a sample of 500"}].',
  '   d. Call `ask_user_decision` "Proceed with this extraction plan?" options',
  '      [{"label":"Yes, extract"}, {"label":"No, cancel"}].',
  '   e. If they approve, call `extract_dataset` for the dir; pass `gold_derivation` if there was a',
  '      "goldDerivation" clarification, and `limit` = the chosen sample size (a number; omit for "all").',
  '      Then report the counts (pairs, with silver, with human).',
  '   If they chose "Something else" or cancelled, do not extract.',
  '6. Reply with one line starting "DONE:".',
  '',
  'Do not invent fields the inventory does not show. Report only what is actually there.',
].join('\n')

export interface BootPrepOptions {
  model?: string
  sessionId?: string
  adapter?: { provider: string; model: string; adapter: LlmAdapter }
  deps: PrepAgentDeps
}

export interface PrepAgentHarness {
  ctx: Context
  agent: Agent
  runTask: (dir: string) => Promise<void>
  dispose: () => Promise<void>
}

export async function bootPrepAgent(opts: BootPrepOptions): Promise<PrepAgentHarness> {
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

  const { tools } = createPrepTools(opts.deps)
  for (const tool of tools) ctx.tools.register(tool)

  const agent = ctx.agentLoop.create(SessionId(opts.sessionId ?? `prep-${Date.now()}`), { provider, model })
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
  const task = `I have a benchmark dataset in this folder but I don't really know what's in it: ${dir}\nPlease inspect it, read its README, and tell me what it contains — then ask me what to extract.`
  const idle = waitForIdle(ctx, agent)
  agent.followup(createUserMessage({ content: [{ type: 'text', text: task }], source: { kind: 'user' } }))
  await idle
}
