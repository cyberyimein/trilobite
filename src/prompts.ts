import { getBrainPrompts } from './brain/context.ts'
import { getCerebellumPrompts } from './cerebellum/context.ts'

/**
 * Compatibility re-exports for runtime system prompts.
 * Static source text now lives in src/prompts.yaml, src/brain/prompts.yaml, and src/cerebellum/prompts.yaml.
 */
export const BRAIN_SYSTEM_PROMPT = getBrainPrompts().systemPrompt
export const CEREBELLUM_SYSTEM_PROMPT = getCerebellumPrompts().systemPrompt
export const CEREBELLUM_OPCODE_ONLY_SYSTEM_PROMPT = getCerebellumPrompts().opcodeOnlySystemPrompt
