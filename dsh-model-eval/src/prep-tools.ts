/**
 * Tools for the DATA PREPARATION agent — discovery AND extraction. The model:
 *   inspect_dataset → read_doc → [report] → ask_user_decision (what to extract)
 *   → propose_extraction_plan → ask_user_decision (approve plan) → extract_dataset
 *
 * Discovery answers "what's in here?"; extraction joins the (possibly multi-file)
 * dataset into normalized image-text records with silver + human labels.
 */

import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { defineTool } from '@deepseek-ai/dsh-tools'
import type { ToolDefinition, JsonValue } from '@deepseek-ai/dsh-tools'
import { inspectDataset, inventorySummary, type DatasetInventory } from './inspect.ts'
import { proposeExtractionPlan, joinDataset, describePlan, type ExtractionPlan } from './extract.ts'
import type { CleanRecord } from './clean.ts'

export interface DecisionOption { label: string; description?: string }
export interface PrepAgentDeps {
  askDecision: (question: string, options: DecisionOption[]) => Promise<string>
  /** Write the extracted records + a summary; returns where the dataset landed. */
  persist: (records: CleanRecord[], summaryMd: string) => Promise<{ output: string }>
}

const LABEL = /* schema helper */ { type: 'string' } as const

export function createPrepTools(deps: PrepAgentDeps): { tools: ToolDefinition[]; inventories: Map<string, DatasetInventory> } {
  const inventories = new Map<string, DatasetInventory>()
  const plans = new Map<string, ExtractionPlan>()
  const invOf = (dir: string) => { const i = inventories.get(dir) ?? inspectDataset(dir); inventories.set(dir, i); return i }

  const inspectTool = defineTool({
    name: 'inspect_dataset',
    description:
      'Look inside a dataset folder and report an inventory: images, annotation/data files with their '
      + 'columns, documentation files, and findings for image-text pairs, silver (machine) labels, and gold '
      + '(human) labels. Call this first.',
    parameters: { dir: { type: 'string', required: true, description: 'Path to the dataset folder.' } },
    output: { schema: { type: 'object', additionalProperties: true, properties: {} }, render: (_a, v) => [{ type: 'text', text: JSON.stringify(v) }] },
    async execute(args) { return inventorySummary(invOf(args.dir)) as Record<string, JsonValue> },
  })

  const readDocTool = defineTool({
    name: 'read_doc',
    description: 'Read a documentation file (e.g. the dataset README) so you can explain the dataset accurately.',
    parameters: { dir: { type: 'string', required: true }, path: { type: 'string', required: true, description: 'Doc path relative to the dataset folder.' } },
    output: { schema: { type: 'object', additionalProperties: false, properties: { text: { ...LABEL, required: true } } }, render: (_a, v) => [{ type: 'text', text: JSON.stringify(v) }] },
    async execute(args) {
      try { return { text: readFileSync(join(args.dir, args.path), 'utf8').slice(0, 8000) } }
      catch (e) { return { text: `(could not read ${args.path}: ${e instanceof Error ? e.message : String(e)})` } }
    },
  })

  const askTool = defineTool({
    name: 'ask_user_decision',
    description:
      'Ask the user to choose among options (put your recommendation first). Give each option a short '
      + 'description explaining the trade-off — the user may not know the choices, so suggestions help.',
    parameters: {
      question: { ...LABEL, required: true },
      options: {
        type: 'array', required: true,
        items: { type: 'object', additionalProperties: false, properties: { label: { ...LABEL, required: true }, description: { ...LABEL } } },
      },
    },
    output: { schema: { type: 'object', additionalProperties: false, properties: { choice: { ...LABEL, required: true } } }, render: (_a, v) => [{ type: 'text', text: JSON.stringify(v) }] },
    async execute(args) { return { choice: await deps.askDecision(args.question, args.options) } },
  })

  const planTool = defineTool({
    name: 'propose_extraction_plan',
    description:
      'Work out how to join this dataset into image-text pairs with silver + human labels. Returns which file '
      + 'and column supplies each part (across multiple files if needed). Call this after the user says what to '
      + 'extract, and show the plan for approval before extracting.',
    parameters: { dir: { type: 'string', required: true } },
    output: {
      schema: { type: 'object', additionalProperties: false, properties: {
        plan_lines: { type: 'array', required: true, items: { type: 'string' } },
        clarifications: {
          type: 'array', required: true,
          items: { type: 'object', additionalProperties: false, properties: {
            id: { ...LABEL, required: true },
            question: { ...LABEL, required: true },
            options: { type: 'array', required: true, items: { type: 'object', additionalProperties: false, properties: { label: { ...LABEL, required: true }, description: { ...LABEL } } } },
          } },
        },
      } },
      render: (_a, v) => [{ type: 'text', text: JSON.stringify(v) }],
    },
    async execute(args) {
      const proposed = proposeExtractionPlan(invOf(args.dir))
      if (!proposed) throw new Error('could not work out an extraction plan (no image-text/caption source found)')
      plans.set(args.dir, proposed.plan)
      return { plan_lines: describePlan(proposed.plan), clarifications: proposed.clarifications }
    },
  })

  const extractTool = defineTool({
    name: 'extract_dataset',
    description: 'Apply the approved plan: join the files and write the normalized dataset (dataset.jsonl/.csv/summary.md). Call last.',
    parameters: {
      dir: { type: 'string', required: true },
      gold_derivation: { ...LABEL, description: 'If the gold label is derived from ratings, the user\'s chosen derivation (the exact option label they picked).' },
      limit: { type: 'integer', description: 'How many pairs to extract (the user\'s chosen sample size); omit for all.' },
    },
    output: {
      schema: { type: 'object', additionalProperties: false, properties: {
        pairs: { type: 'integer', required: true },
        with_image: { type: 'integer', required: true },
        with_silver: { type: 'integer', required: true },
        with_human: { type: 'integer', required: true },
        output: { ...LABEL, required: true },
      } },
      render: (_a, v) => [{ type: 'text', text: JSON.stringify(v) }],
    },
    async execute(args) {
      const plan = plans.get(args.dir) ?? proposeExtractionPlan(invOf(args.dir))?.plan
      if (!plan) throw new Error('no extraction plan available')
      const stats = joinDataset(args.dir, plan, { ...(args.gold_derivation ? { goldDerivation: args.gold_derivation } : {}) }, args.limit)
      const summary = [
        '# Extraction summary', '',
        `- image-text pairs: **${stats.pairs}**`,
        `- with an image on disk: **${stats.withImage}**`,
        `- with a silver (model) label: **${stats.withSilver}**`,
        `- with a human label: **${stats.withHuman}**`, '',
        '## Plan used', '', ...describePlan(plan).map(l => `- ${l}`), '',
        '## Schema', '',
        '| field | meaning |', '|---|---|',
        '| `image` | image path (resolved from the join key) |',
        '| `text` | the caption paired with the image |',
        '| `silverLabel` | the model/LM label from the benchmark |',
        '| `humanLabel` | the human label from the benchmark |',
      ].join('\n')
      const { output } = await deps.persist(stats.records, summary)
      return { pairs: stats.pairs, with_image: stats.withImage, with_silver: stats.withSilver, with_human: stats.withHuman, output }
    },
  })

  return { tools: [inspectTool, readDocTool, askTool, planTool, extractTool], inventories }
}

/** A deterministic plain-language report from the inventory (used for mock mode). */
export function templateReport(inv: DatasetInventory): string {
  const f = inv.findings
  const yn = (b: boolean) => (b ? 'Yes' : 'No')
  const files = inv.dataFiles.map(d => `\`${d.path}\` (${d.kind}, ${d.rowsPreview} rows: ${d.columns.join(', ') || 'unknown columns'})`).join('\n  - ')
  return [
    `Here is what I found in this dataset (${inv.totalFiles} files, ${inv.images.count} images):`,
    '',
    `- **Image-text pairs?** ${yn(f.hasImageText)}`,
    `- **Silver (machine) labels?** ${yn(f.hasSilverLabels)}`,
    `- **Gold (human) labels?** ${yn(f.hasGoldLabels)}`,
    '',
    'Data files:',
    `  - ${files || '(none)'}`,
    '',
    ...(inv.docs.length ? [`I also read the documentation (${inv.docs.map(d => d.path).join(', ')}).`, ''] : []),
    'Notes:',
    ...f.notes.map(n => `  - ${n}`),
  ].join('\n')
}
