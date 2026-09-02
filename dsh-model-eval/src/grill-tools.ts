/**
 * Tools for the GRILLING agent (Step 2). Borrowed from mattpocock's
 * grill-with-docs: the agent computes facts itself, then interviews the user one
 * question at a time (numbered, with options + a recommended answer), grounded in
 * real data, and writes the resolved understanding to PROTOCOL.md.
 */

import { defineTool } from '@deepseek-ai/dsh-tools'
import type { ToolDefinition, JsonValue } from '@deepseek-ai/dsh-tools'
import { computeLabelFacts, type LabelFacts } from './facts.ts'

export interface GrillOption { label: string; description?: string }
export interface GrillDeps {
  /** Ask one numbered question; returns the chosen option label. */
  ask: (q: { number: number; title: string; question: string; options: GrillOption[] }) => Promise<string>
  /** Write the finished PROTOCOL.md; returns where it landed. */
  writeProtocol: (markdown: string) => Promise<{ output: string }>
}

const S = { type: 'string' } as const

export function createGrillTools(deps: GrillDeps): { tools: ToolDefinition[]; facts: Map<string, LabelFacts> } {
  const facts = new Map<string, LabelFacts>()

  const analyzeTool = defineTool({
    name: 'analyze_labels',
    description:
      'Compute facts about the prepared dataset (label values, how often the silver/model label agrees with '
      + 'the human label, concrete disagreement examples, missing labels). Call this FIRST so your questions are '
      + 'grounded in real numbers — never ask the user to look things up you can compute.',
    parameters: { dir: { ...S, required: true, description: 'The prepared dataset folder (uses <dir>/cleaned/dataset.jsonl).' } },
    output: { schema: { type: 'object', additionalProperties: true, properties: {} }, render: (_a, v) => [{ type: 'text', text: JSON.stringify(v) }] },
    async execute(args) {
      const f = computeLabelFacts(args.dir)
      facts.set(args.dir, f)
      return f as unknown as Record<string, JsonValue>
    },
  })

  const askTool = defineTool({
    name: 'ask_user_question',
    description:
      'Ask the user ONE interview question. Number it, give a short title, and offer 2–4 concrete options — put '
      + 'your RECOMMENDED option first and give each option a one-line description (the user may not know the '
      + 'choices). Ground the question in a fact or a real example row from analyze_labels.',
    parameters: {
      number: { type: 'integer', required: true },
      title: { ...S, required: true, description: 'Short title, e.g. "Ground truth" or "Metric".' },
      question: { ...S, required: true },
      options: {
        type: 'array', required: true,
        items: { type: 'object', additionalProperties: false, properties: { label: { ...S, required: true }, description: { ...S } } },
      },
    },
    output: { schema: { type: 'object', additionalProperties: false, properties: { choice: { ...S, required: true } } }, render: (_a, v) => [{ type: 'text', text: JSON.stringify(v) }] },
    async execute(args) { return { choice: await deps.ask({ number: args.number, title: args.title, question: args.question, options: args.options }) } },
  })

  const writeTool = defineTool({
    name: 'write_protocol',
    description:
      'Write PROTOCOL.md capturing the resolved understanding. Include a "Glossary" (what each label means) and '
      + 'a "Protocol" section (the locked decisions: ground truth, metric, threshold, human budget, success bar, '
      + 'output). Call this last, once nothing is left unclear.',
    parameters: { markdown: { ...S, required: true, description: 'The full PROTOCOL.md content in Markdown.' } },
    output: { schema: { type: 'object', additionalProperties: false, properties: { output: { ...S, required: true } } }, render: (_a, v) => [{ type: 'text', text: JSON.stringify(v) }] },
    async execute(args) { return deps.writeProtocol(args.markdown) },
  })

  return { tools: [analyzeTool, askTool, writeTool], facts }
}
