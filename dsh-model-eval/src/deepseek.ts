/**
 * DeepSeek labeling via the Harness LLM seam.
 *
 * We boot a tiny Cordis context with three plugins:
 *   - LlmRuntime          → provides `ctx.llm`
 *   - FileAttachmentStore  → provides `ctx.attachments` (our local image store)
 *   - LlmDeepSeek          → registers the `deepseek-official` provider route
 *
 * Then we send one caption+image message to the vision model and read back a
 * label. The DeepSeek API key is picked up from `DEEPSEEK_API_KEY` in the
 * environment (loaded from `.env` by the CLI); we never handle it directly.
 */

import { Context } from '@deepseek-ai/cordis'
import LlmRuntime, { BlockAssembler, createUserMessage } from '@deepseek-ai/dsh-llm'
import type { FinishReason, TokenUsage } from '@deepseek-ai/dsh-llm'
import * as LlmDeepSeek from '@deepseek-ai/dsh-llm-deepseek'
import type { ImageAttachmentRef } from '@deepseek-ai/dsh-attachment'
import { FileAttachmentStore } from './attachment-store.ts'

/** The only vision-capable DeepSeek model on the API today. */
export const VISION_MODEL = 'deepseek-v4-flash-vision-exp'
const PROVIDER = 'deepseek-official'

/** The label space for this v0 agent: does the caption match the image? */
export type Label = 'match' | 'mismatch' | 'uncertain'

export interface AiLabel {
  label: Label
  reason: string
  /**
   * The model's reasoning trace (thinking mode). This is the signal HERO cares
   * about: a case's reliability can be judged from *how* the model reasoned,
   * not just its final answer. Empty if the model returned no reasoning.
   */
  reasoning: string
  /** Raw model text, kept for debugging / auditing. */
  raw: string
  usage?: TokenUsage
}

/** Per-call generation controls. */
export interface LabelOptions {
  /** 0 = deterministic. Raise (e.g. 0.8) so self-consistency passes can differ. */
  temperature?: number
  maxTokens?: number
}

const SYSTEM_PROMPT = [
  'You are a strict image-caption evaluation assistant.',
  'You are shown one image and one caption that claims to describe it.',
  'Decide whether the caption accurately describes the image.',
  'Reply with ONLY a compact JSON object, no markdown, of the form:',
  '{"label": "match" | "mismatch" | "uncertain", "reason": "<one short sentence>"}',
  '- "match": the caption is an accurate description of the image.',
  '- "mismatch": the caption is wrong, misleading, or describes something not present.',
  '- "uncertain": the image is too ambiguous to judge.',
].join('\n')

export interface EvalContext {
  ctx: Context
  attachments: FileAttachmentStore
  dispose: () => Promise<void>
}

/** Boot the harness runtime + DeepSeek adapter. Remember to call dispose(). */
export async function bootEvalContext(): Promise<EvalContext> {
  const ctx = new Context()
  await ctx.plugin(LlmRuntime)
  await ctx.plugin(FileAttachmentStore)
  // Thinking is left at the provider default (enabled) so we capture a
  // reasoning trace — the reliability signal HERO's routing is built on.
  // (We intentionally do NOT force a reasoning effort: if a model advertises
  // no reasoning, forcing one would error; the default adapts per model.)
  await ctx.plugin(LlmDeepSeek, {})
  return {
    ctx,
    attachments: ctx.attachments as FileAttachmentStore,
    dispose: () => ctx.fiber.dispose(),
  }
}

/** Best-effort JSON extraction from a model reply (tolerates stray prose/fences). */
function parseLabel(raw: string): { label: Label; reason: string } {
  const start = raw.indexOf('{')
  const end = raw.lastIndexOf('}')
  if (start !== -1 && end > start) {
    try {
      const obj = JSON.parse(raw.slice(start, end + 1)) as { label?: unknown; reason?: unknown }
      const label = obj.label === 'match' || obj.label === 'mismatch' || obj.label === 'uncertain'
        ? obj.label
        : 'uncertain'
      const reason = typeof obj.reason === 'string' ? obj.reason : ''
      return { label, reason }
    } catch {
      // fall through to the heuristic below
    }
  }
  const lowered = raw.toLowerCase()
  if (lowered.includes('mismatch')) return { label: 'mismatch', reason: raw.trim() }
  if (lowered.includes('match')) return { label: 'match', reason: raw.trim() }
  return { label: 'uncertain', reason: raw.trim() }
}

/**
 * Ask DeepSeek to label one caption-image pair.
 * @param eval - a booted context from {@link bootEvalContext}
 * @param caption - the caption claiming to describe the image
 * @param imagePath - path to a local image file (png/jpeg/webp/gif)
 */
export async function labelCaptionImage(
  ev: EvalContext,
  caption: string,
  imagePath: string,
  options: LabelOptions = {},
): Promise<AiLabel> {
  const imageRef = await ev.attachments.loadFromFile(imagePath)
  return labelCaptionImageRef(ev, caption, imageRef, options)
}

/**
 * Same as {@link labelCaptionImage}, but for an image already saved to the
 * attachment store (e.g. bytes uploaded through the web UI).
 */
export async function labelCaptionImageRef(
  ev: EvalContext,
  caption: string,
  imageRef: ImageAttachmentRef,
  options: LabelOptions = {},
): Promise<AiLabel> {
  const message = createUserMessage({
    content: [
      { type: 'text', text: `Caption: ${caption}` },
      { type: 'image', attachment: imageRef },
    ],
    source: { kind: 'plugin', plugin: 'model-eval' },
  })

  const assembler = new BlockAssembler()
  for await (const chunk of ev.ctx.llm.stream({
    provider: PROVIDER,
    model: VISION_MODEL,
    system: SYSTEM_PROMPT,
    messages: [message],
    temperature: options.temperature ?? 0,
    maxTokens: options.maxTokens ?? 700,
  })) {
    assembler.push(chunk)
  }

  const finish: FinishReason = assembler.finish
  if (finish.kind === 'error' || finish.kind === 'aborted') {
    throw new Error(`DeepSeek request ${finish.kind}: ${finish.failure.code} — ${finish.failure.message}`)
  }

  const built = assembler.message({ kind: 'model', provider: PROVIDER, model: VISION_MODEL })
  const textOf = (type: 'text' | 'reasoning'): string =>
    built.content
      .filter((b): b is { type: typeof type; text: string } => b.type === type)
      .map(b => b.text)
      .join('')
      .trim()

  const raw = textOf('text')
  const reasoning = textOf('reasoning')
  const { label, reason } = parseLabel(raw)
  return { label, reason, reasoning, raw, ...(assembler.usage ? { usage: assembler.usage } : {}) }
}
