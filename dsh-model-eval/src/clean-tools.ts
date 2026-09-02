/**
 * Tools for the INTERACTIVE cleaning agent. The DeepSeek model orchestrates:
 *   analyze_benchmark → ask_user_decision (columns, missing-caption policy) → write_cleaned_dataset
 *
 * The whole point of this version is that the human makes the calls — the agent
 * detects the structure, but asks YOU which column is the caption, whether to
 * drop uncaptioned images, etc., via `ask_user_decision`.
 */

import { defineTool } from '@deepseek-ai/dsh-tools'
import type { ToolDefinition } from '@deepseek-ai/dsh-tools'
import { analyzeBenchmark, buildReport, type BenchmarkAnalysis, type CleanReport } from './clean.ts'

export interface CleanAgentDeps {
  /** Ask the user to choose one of `options` for a decision; returns the chosen string. */
  askDecision: (question: string, options: string[]) => Promise<string>
  /** Persist a finished report (jsonl/csv/summary) and return where it went. */
  persist: (report: CleanReport) => Promise<{ output: string }>
}

export function createCleanTools(deps: CleanAgentDeps): ToolDefinition[] {
  const analyses = new Map<string, BenchmarkAnalysis>()

  const analyzeTool = defineTool({
    name: 'analyze_benchmark',
    description:
      'Inspect a benchmark folder and report its structure: images found, the annotation file, and the '
      + 'candidate columns with the detected image/text/label columns. Call this first. Does not change anything.',
    parameters: { dir: { type: 'string', required: true, description: 'Path to the benchmark folder.' } },
    output: {
      schema: {
        type: 'object', additionalProperties: false, properties: {
          images: { type: 'integer', required: true },
          annotation_file: { type: 'string' },
          columns: { type: 'array', required: true, items: { type: 'string' } },
          detected_image: { type: 'string' },
          detected_text: { type: 'string' },
          detected_silver: { type: 'string' },
          detected_human: { type: 'string' },
        },
      },
      render: (_a, v) => [{ type: 'text', text: JSON.stringify(v) }],
    },
    async execute(args) {
      const a = analyzeBenchmark(args.dir)
      analyses.set(args.dir, a)
      return {
        images: a.images.length,
        ...(a.annotationFile ? { annotation_file: a.annotationFile } : {}),
        columns: a.columns.map(c => c.key),
        ...(a.detected.image ? { detected_image: a.detected.image } : {}),
        ...(a.detected.text ? { detected_text: a.detected.text } : {}),
        ...(a.detected.silver ? { detected_silver: a.detected.silver } : {}),
        ...(a.detected.human ? { detected_human: a.detected.human } : {}),
      }
    },
  })

  const askTool = defineTool({
    name: 'ask_user_decision',
    description:
      'Ask the user to make one cleaning decision by choosing among options. Put your recommended option first. '
      + 'Use this to confirm which column is the image, which is the caption, and how to handle images with no caption.',
    parameters: {
      question: { type: 'string', required: true },
      options: { type: 'array', required: true, items: { type: 'string' }, description: 'The choices to show the user.' },
    },
    output: {
      schema: { type: 'object', additionalProperties: false, properties: { choice: { type: 'string', required: true } } },
      render: (_a, v) => [{ type: 'text', text: JSON.stringify(v) }],
    },
    async execute(args) {
      return { choice: await deps.askDecision(args.question, args.options) }
    },
  })

  const writeTool = defineTool({
    name: 'write_cleaned_dataset',
    description:
      'Apply the user\'s decisions and write the cleaned dataset (dataset.jsonl/.csv/summary.md). '
      + 'Call this last, after confirming the columns and the missing-caption policy with the user.',
    parameters: {
      dir: { type: 'string', required: true },
      image_col: { type: 'string', required: true, description: 'The column the user confirmed as the image.' },
      text_col: { type: 'string', required: true, description: 'The column the user confirmed as the caption.' },
      silver_col: { type: 'string', description: 'The column holding the model/LM label (→ silverLabel).' },
      human_col: { type: 'string', description: 'The column holding the human label (→ humanLabel).' },
      drop_missing_caption: { type: 'boolean', required: true, description: 'true if the user chose to drop images with no caption.' },
    },
    output: {
      schema: {
        type: 'object', additionalProperties: false, properties: {
          records: { type: 'integer', required: true },
          complete_pairs: { type: 'integer', required: true },
          missing_caption: { type: 'integer', required: true },
          unmatched_rows: { type: 'integer', required: true },
          output: { type: 'string', required: true },
        },
      },
      render: (_a, v) => [{ type: 'text', text: JSON.stringify(v) }],
    },
    async execute(args) {
      const analysis = analyses.get(args.dir) ?? analyzeBenchmark(args.dir)
      const report = buildReport(analysis, {
        imageCol: args.image_col,
        textCol: args.text_col,
        silverCol: args.silver_col ?? analysis.detected.silver,
        humanCol: args.human_col ?? analysis.detected.human,
        dropMissingCaption: args.drop_missing_caption,
      })
      const { output } = await deps.persist(report)
      return {
        records: report.records.length,
        complete_pairs: report.completePairs,
        missing_caption: report.missingCaption.length,
        unmatched_rows: report.unmatchedAnnotations.length,
        output,
      }
    },
  })

  return [analyzeTool, askTool, writeTool]
}
