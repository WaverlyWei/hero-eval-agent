/**
 * Offline test of the harness-native agent loop: a scripted mock adapter plays
 * the DeepSeek model, and stub tool deps replace real API / terminal / disk.
 * We assert the model orchestrates our tools correctly for both routes.
 *
 *   npm run test:agent
 */

import assert from 'node:assert/strict'
import { bootAgent } from '../src/agent.ts'
import type { EvalRecord } from '../src/evaluate.ts'
import type { AiOutcome } from '../src/harness-tools.ts'
import { MockAdapter, toolCallResponse, textResponse } from '../src/mock-adapter.ts'

const CAPTION = 'a QR code on a white background'
const IMAGE = '/tmp/example.png'

async function scenarioUnreliableRoutesToHuman(): Promise<void> {
  const recorded: EvalRecord[] = []
  const outcome: AiOutcome = {
    consensusLabel: 'match',
    agreed: false, // passes disagree → the model should route to a human
    samples: [
      { label: 'match', reason: 'looks like a QR code', reasoning: 'square modules on white' },
      { label: 'mismatch', reason: 'could be a barcode', reasoning: 'uncertain about the pattern' },
    ],
  }
  // The model's scripted decisions: label → (disagree) ask human → record → done.
  const adapter = new MockAdapter([
    toolCallResponse('c1', 'label_caption_image', { caption: CAPTION, image_path: IMAGE, passes: 2 }),
    toolCallResponse('c2', 'request_human_label', { caption: CAPTION, image_path: IMAGE }),
    toolCallResponse('c3', 'record_result', { caption: CAPTION, image_path: IMAGE, human_label: 'mismatch' }),
    textResponse('DONE: recorded, deferred to human.'),
  ])
  const h = await bootAgent({
    sessionId: 'test-unreliable',
    adapter: { provider: 'mock', model: 'mock', adapter },
    deps: {
      label: async () => outcome,
      askHuman: async () => 'mismatch',
      record: async r => { recorded.push(r) },
    },
  })
  try {
    const transcript = await h.runTask({ caption: CAPTION, imagePath: IMAGE })
    assert.equal(recorded.length, 1, 'exactly one record written')
    const r = recorded[0]
    assert.equal(r.reliable, false, 'passes disagreed → unreliable')
    assert.equal(r.deferredToHuman, true, 'routed to human')
    assert.equal(r.humanLabel, 'mismatch')
    assert.equal(r.ai.label, 'match', 'consensus label recorded')
    assert.equal(r.agreement, false, 'human(mismatch) != ai(match)')
    assert.ok(transcript.some(l => l.includes('label_caption_image')), 'transcript shows label tool call')
    assert.ok(transcript.some(l => l.includes('request_human_label')), 'transcript shows human tool call')
    console.log('  ✓ unreliable → routed to human, recorded with agreement=false')
  } finally {
    await h.dispose()
  }
}

async function scenarioReliableAccepts(): Promise<void> {
  const recorded: EvalRecord[] = []
  let humanAsked = false
  const outcome: AiOutcome = {
    consensusLabel: 'match',
    agreed: true, // passes agree → accept without a human
    samples: [
      { label: 'match', reason: 'clearly a QR code', reasoning: 'square finder patterns present' },
      { label: 'match', reason: 'a QR code on white', reasoning: 'high-contrast modules' },
    ],
  }
  const adapter = new MockAdapter([
    toolCallResponse('c1', 'label_caption_image', { caption: CAPTION, image_path: IMAGE, passes: 2 }),
    toolCallResponse('c2', 'record_result', { caption: CAPTION, image_path: IMAGE }),
    textResponse('DONE: recorded, AI label accepted.'),
  ])
  const h = await bootAgent({
    sessionId: 'test-reliable',
    adapter: { provider: 'mock', model: 'mock', adapter },
    deps: {
      label: async () => outcome,
      askHuman: async () => { humanAsked = true; return 'match' },
      record: async r => { recorded.push(r) },
    },
  })
  try {
    await h.runTask({ caption: CAPTION, imagePath: IMAGE })
    assert.equal(recorded.length, 1)
    const r = recorded[0]
    assert.equal(r.reliable, true, 'passes agreed → reliable')
    assert.equal(r.deferredToHuman, false, 'not deferred')
    assert.equal(r.agreement, null)
    assert.equal(humanAsked, false, 'no human involved on the reliable path')
    console.log('  ✓ reliable → AI label accepted, no human')
  } finally {
    await h.dispose()
  }
}

console.log('harness-native agent loop:')
await scenarioUnreliableRoutesToHuman()
await scenarioReliableAccepts()
console.log('all agent-loop tests passed ✅')
