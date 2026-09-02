/**
 * The eval agent's TOOLS, defined against the harness tool registry
 * (`ctx.tools.register(defineTool(...))`). In the harness-native version the
 * DeepSeek model itself orchestrates the workflow by CALLING these tools:
 *
 *   label_caption_image → (model reads the passes/traces, judges reliability)
 *                         → request_human_label (only if unreliable)
 *                         → record_result
 *
 * The tool bodies take injected dependencies so the whole loop can be driven
 * by a scripted mock adapter in tests — no API key, no cost.
 */

import { defineTool } from '@deepseek-ai/dsh-tools'
import type { ToolDefinition } from '@deepseek-ai/dsh-tools'
import type { Label, AiLabel } from './deepseek.ts'
import type { EvalRecord } from './evaluate.ts'

/** Result of labeling one pair several times (self-consistency). */
export interface AiOutcome {
  consensusLabel: Label
  /** Did every pass produce the same label? */
  agreed: boolean
  samples: { label: Label; reason: string; reasoning: string }[]
}

export interface EvalToolDeps {
  /** Run the AI labeler `passes` times over one caption-image pair. */
  label: (caption: string, imagePath: string, passes: number) => Promise<AiOutcome>
  /**
   * Obtain a human label — or `null` when no human is available (e.g. the
   * labeling budget is exhausted). A `null` return is how budget-aware routing
   * declines a case: the agent then records its own label instead.
   */
  askHuman: (caption: string, imagePath: string) => Promise<Label | null>
  /** Persist one finished evaluation record. */
  record: (record: EvalRecord) => Promise<void>
}

const LABEL_SCHEMA = { type: 'string', enum: ['match', 'mismatch', 'uncertain'] } as const

/**
 * Build the three eval tools. They share a small per-run memory so
 * `record_result` can reconstruct a full record (samples, reliability) without
 * the model having to echo everything back.
 */
export function createEvalTools(deps: EvalToolDeps): ToolDefinition[] {
  const lastByPath = new Map<string, AiOutcome>()

  const labelTool = defineTool({
    name: 'label_caption_image',
    description:
      'Label whether a caption accurately describes an image, running the vision model several '
      + 'times (self-consistency). Returns each pass\'s label + reasoning trace and whether they all agreed. '
      + 'Use the agreement and the reasoning traces to judge whether the AI\'s judgment is reliable.',
    parameters: {
      caption: { type: 'string', required: true, description: 'The caption to evaluate.' },
      image_path: { type: 'string', required: true, description: 'Path to the local image file.' },
      passes: { type: 'integer', description: 'How many independent passes to run (default 2).' },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        properties: {
          consensus_label: LABEL_SCHEMA,
          agreed: { type: 'boolean', required: true },
          samples: {
            type: 'array',
            required: true,
            items: {
              type: 'object',
              additionalProperties: false,
              properties: {
                label: { ...LABEL_SCHEMA, required: true },
                reasoning: { type: 'string', required: true },
              },
            },
          },
        },
      },
      render: (_a, v) => [{ type: 'text', text: JSON.stringify(v) }],
    },
    async execute(args) {
      const outcome = await deps.label(args.caption, args.image_path, args.passes ?? 2)
      lastByPath.set(args.image_path, outcome)
      return {
        consensus_label: outcome.consensusLabel,
        agreed: outcome.agreed,
        samples: outcome.samples.map(s => ({ label: s.label, reasoning: s.reasoning })),
      }
    },
  })

  const humanTool = defineTool({
    name: 'request_human_label',
    description:
      'Try to route this case to a human labeler. Only call this when the AI passes disagree '
      + '(the case is unreliable). The human budget is limited: if it is exhausted, this returns '
      + '{"available": false} and you must record your own consensus label instead.',
    parameters: {
      caption: { type: 'string', required: true },
      image_path: { type: 'string', required: true },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        properties: {
          available: { type: 'boolean', required: true },
          label: { ...LABEL_SCHEMA, description: 'The human label, present only when available is true.' },
        },
      },
      render: (_a, v) => [{ type: 'text', text: JSON.stringify(v) }],
    },
    async execute(args) {
      const label = await deps.askHuman(args.caption, args.image_path)
      return label ? { available: true, label } : { available: false }
    },
  })

  const recordTool = defineTool({
    name: 'record_result',
    description:
      'Record the finished evaluation for this pair. Provide the human label only if you routed '
      + 'the case to a human. Call this exactly once, last.',
    parameters: {
      caption: { type: 'string', required: true },
      image_path: { type: 'string', required: true },
      human_label: { ...LABEL_SCHEMA, description: 'The human label, if the case was deferred.' },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        properties: {
          recorded: { type: 'boolean', required: true },
          agreement: { type: 'boolean' },
        },
      },
      render: (_a, v) => [{ type: 'text', text: JSON.stringify(v) }],
    },
    async execute(args) {
      const outcome = lastByPath.get(args.image_path)
      if (!outcome) {
        throw new Error(`record_result called before label_caption_image for "${args.image_path}"`)
      }
      const matching = outcome.samples.find(s => s.label === outcome.consensusLabel) ?? outcome.samples[0]
      const ai: AiLabel = {
        label: outcome.consensusLabel,
        reason: matching?.reason ?? '',
        reasoning: matching?.reasoning ?? '',
        raw: '',
      }
      const deferred = args.human_label !== undefined
      const agreement = deferred ? args.human_label === outcome.consensusLabel : null
      const disagree = `AI passes disagreed (${outcome.samples.map(s => s.label).join(', ')})`
      const routingReason = outcome.agreed
        ? `all ${outcome.samples.length} AI passes agreed on "${outcome.consensusLabel}" → reliable, accepted`
        : deferred
          ? `${disagree} → unreliable, routed to human ($10)`
          : `${disagree} → unreliable, but human budget exhausted → AI fallback label used`
      const record: EvalRecord = {
        timestamp: new Date().toISOString(),
        caption: args.caption,
        imagePath: args.image_path,
        strategy: 'self-consistency',
        ai,
        samples: outcome.samples.map(s => ({ label: s.label, reason: s.reason, reasoning: s.reasoning, raw: '' })),
        reliable: outcome.agreed,
        routingReason,
        deferredToHuman: deferred,
        ...(args.human_label !== undefined ? { humanLabel: args.human_label } : {}),
        agreement,
      }
      await deps.record(record)
      return { recorded: true, ...(agreement !== null ? { agreement } : {}) }
    },
  })

  return [labelTool, humanTool, recordTool]
}
