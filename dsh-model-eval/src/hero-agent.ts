/**
 * Step 3 — the HERO reveal. Now that the user understands their data (from
 * Steps 1–2), this agent INTRODUCES and explains HERO, runs it, and reports the
 * model-performance estimate µ̂ with a confidence interval versus the biased
 * majority-vote baseline.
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
import { createHeroTools, type HeroDeps, type HeroOidConfig } from './hero-tools.ts'

const ORCHESTRATOR_MODEL = 'deepseek-v4-flash'

const PERSONA_OID = [
  'You are presenting the evaluation METHOD (Step 3) on the user\'s REAL data. They have just understood their data:',
  'multiple caption models, plentiful but noisy human ratings, and only a scarce set of heavily-rated "gold" pairs.',
  'NOW introduce the method built for exactly this: HERO (History Enhanced RObust model evaluation).',
  '',
  'First, EXPLAIN HERO in plain language (a short paragraph, tied to their data):',
  '- The goal is µ = each model\'s TRUE good-caption rate, P(caption is good).',
  '- In practice you score the current round CHEAPLY (a few raters per caption), which is BIASED.',
  '- HERO uses the historical full-rating gold to learn how that cheap score distorts the truth, then corrects it',
  '  → a bias-reduced estimate (HERO-1).',
  '- It then uses a shared covariate (here, how the OTHER models did on the same image), whose mean is known',
  '  precisely from the large historical set, as a control variate to cut variance → a tighter estimate (HERO-2).',
  '- The result is µ̂ with a confidence interval — reliable and sensitive.',
  '',
  'Then call `run_hero_oid` (no arguments). Finally REPORT the SINGLE headline first: the pooled overall good-caption',
  'rate µ̂ with its 95% CI (one number for the whole round), versus the biased cheap-naive baseline and the full-rating',
  'truth. Mention the per-model figures only as a secondary breakdown, and note the per-labeler reliabilities are',
  'internal nuisance parameters, not the headline. Reply with one line starting "DONE:".',
].join('\n')

const PERSONA = [
  'You are presenting the evaluation METHOD (Step 3). The user has just understood their data: plentiful but noisy',
  'silver labels from multiple labelers of varying reliability, a small set of trusted-but-scarce gold labels,',
  'item covariates, and possibly earlier rounds. NOW introduce the method built for exactly this situation: HERO',
  '(History Enhanced RObust model evaluation).',
  '',
  'First, EXPLAIN HERO in plain language (a short paragraph, tied to what they told you):',
  '- The goal is µ = E[Y], the true model-performance rate under the scarce gold labels.',
  '- Naively averaging silver labels is BIASED because labelers differ in reliability.',
  '- HERO uses historical gold to learn each labeler’s reliability (how often they’re right), then re-weights the',
  '  silver labels accordingly → a bias-reduced estimate (HERO-1).',
  '- It then uses the shared covariate (e.g. prompt features), whose average is known precisely from the large',
  '  historical set, as a control variate to cut variance → a tighter estimate (HERO-2).',
  '- The result is µ̂ with a confidence interval — reliable and sensitive.',
  '',
  'Then call `run_hero`. Finally REPORT the numbers: the majority-vote baseline vs HERO-1 vs HERO-2 (each as a',
  'percentage with its 95% CI), and point out how HERO corrects the biased baseline and tightens the interval.',
  'Reply with one line starting "DONE:".',
].join('\n')

export interface BootHeroOptions {
  model?: string
  sessionId?: string
  adapter?: { provider: string; model: string; adapter: LlmAdapter }
  deps: HeroDeps
  /** When set, run HERO on the real OID data in this dir instead of the synthetic demo. */
  oid?: HeroOidConfig
}

export interface HeroAgentHarness { ctx: Context; agent: Agent; runTask: () => Promise<void>; dispose: () => Promise<void> }

export async function bootHeroAgent(opts: BootHeroOptions): Promise<HeroAgentHarness> {
  const ctx = new Context()
  await ctx.plugin(LlmRuntime)
  await ctx.plugin(SessionStore)
  await ctx.plugin(SystemPrompt, { persona: opts.oid ? PERSONA_OID : PERSONA })
  await ctx.plugin(ToolRuntime)
  await ctx.plugin(AgentRegistry)
  await ctx.plugin(AgentLoop, { agents: [] })

  let provider = 'deepseek-official'
  let model = opts.model ?? ORCHESTRATOR_MODEL
  if (opts.adapter) { ctx.llm.registerAdapter([opts.adapter.provider], opts.adapter.adapter); provider = opts.adapter.provider; model = opts.adapter.model }
  else await ctx.plugin(LlmDeepSeek, {})

  for (const tool of createHeroTools(opts.deps, opts.oid)) ctx.tools.register(tool)
  const agent = ctx.agentLoop.create(SessionId(opts.sessionId ?? `hero-${Date.now()}`), { provider, model })
  return { ctx, agent, runTask: () => runTask(ctx, agent, Boolean(opts.oid)), dispose: () => ctx.fiber.dispose() }
}

function waitForIdle(ctx: Context, agent: Agent): Promise<void> {
  return new Promise((resolve) => {
    const dispose = ctx.on('agent/status', ({ agent: subject, status }) => { if (subject === agent && status === 'idle') { dispose(); resolve() } })
  })
}

async function runTask(ctx: Context, agent: Agent, oid = false): Promise<void> {
  const task = oid
    ? 'I now understand my data. Introduce the evaluation method that fits it, run it on my real OID caption data, and report each model\'s estimate with a confidence interval.'
    : 'I now understand my data. Introduce the evaluation method that fits it, run it, and report the estimate with a confidence interval.'
  const idle = waitForIdle(ctx, agent)
  agent.followup(createUserMessage({ content: [{ type: 'text', text: task }], source: { kind: 'user' } }))
  await idle
}
