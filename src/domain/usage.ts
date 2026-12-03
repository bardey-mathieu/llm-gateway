import type { ChatMessage } from './messages.js';

/**
 * Token usage of one request, summed over every model call of the tool loop.
 *
 * `inputTokens` is the whole prompt, cached part included, whatever the provider's convention
 * (OpenAI, DeepSeek and Gemini count cache hits inside the prompt total, Anthropic reports them
 * apart). `cachedInputTokens` is the subset read from the provider's prompt cache, billed at a
 * discount; `cacheWriteInputTokens` the subset written to it, billed at a premium where the
 * provider charges for writes (OpenAI since GPT-5.6, by default; Anthropic when caching is on).
 * `outputTokens` always includes reasoning tokens, because reasoning is billed as output
 * everywhere; `reasoningTokens` is the informative subset.
 */
export interface Usage {
  inputTokens: number;
  cachedInputTokens: number;
  cacheWriteInputTokens: number;
  outputTokens: number;
  reasoningTokens: number;
  /** True when at least one call's usage was estimated instead of reported by the provider. */
  estimated: boolean;
}

export const ZERO_USAGE: Usage = Object.freeze({
  inputTokens: 0,
  cachedInputTokens: 0,
  cacheWriteInputTokens: 0,
  outputTokens: 0,
  reasoningTokens: 0,
  estimated: false,
});

export function addUsage(a: Usage, b: Usage): Usage {
  return {
    inputTokens: a.inputTokens + b.inputTokens,
    cachedInputTokens: a.cachedInputTokens + b.cachedInputTokens,
    cacheWriteInputTokens: a.cacheWriteInputTokens + b.cacheWriteInputTokens,
    outputTokens: a.outputTokens + b.outputTokens,
    reasoningTokens: a.reasoningTokens + b.reasoningTokens,
    estimated: a.estimated || b.estimated,
  };
}

/** Prices are integers: micro-USD per million tokens, so no float ever enters billing. */
export interface Pricing {
  inputMicroUsdPerMTok: number;
  /** Price of input tokens read from the provider's prompt cache. Absent: billed as regular input. */
  cachedInputMicroUsdPerMTok?: number | undefined;
  /** Price of input tokens written to the provider's prompt cache. Absent: billed as regular input. */
  cacheWriteMicroUsdPerMTok?: number | undefined;
  outputMicroUsdPerMTok: number;
}

/**
 * Cost in micro-USD, rounded up once on the total (rounding each part would overcharge by up to
 * one micro-USD per part). BigInt keeps the product exact at any magnitude: a function that sits
 * on the billing path of every request must not throw or lose precision on an absurd figure.
 *
 * In a tool loop every call resends the whole history. On providers that cache automatically,
 * from the second call on most of the input is a cache hit (ignoring the cache price would
 * overstate it up to 30 times), and the new suffix is a cache write (billed 1.25x by OpenAI).
 */
export function costMicroUsd(usage: Usage, pricing: Pricing): number {
  const input = count(usage.inputTokens);
  // Counts above the total would be a provider inconsistency: never bill negative regular input.
  const cached = min(count(usage.cachedInputTokens), input);
  const written = min(count(usage.cacheWriteInputTokens), input - cached);
  const inputPrice = count(pricing.inputMicroUsdPerMTok);
  const numerator =
    (input - cached - written) * inputPrice +
    cached * count(pricing.cachedInputMicroUsdPerMTok ?? pricing.inputMicroUsdPerMTok) +
    written * count(pricing.cacheWriteMicroUsdPerMTok ?? pricing.inputMicroUsdPerMTok) +
    count(usage.outputTokens) * count(pricing.outputMicroUsdPerMTok);
  return Number((numerator + 999_999n) / 1_000_000n);
}

/** BigInt() throws on fractions and NaN: counts are whole and non-negative, a bad figure counts 0. */
function count(value: number): bigint {
  return Number.isFinite(value) && value > 0 ? BigInt(Math.ceil(value)) : 0n;
}

function min(a: bigint, b: bigint): bigint {
  return a < b ? a : b;
}

/**
 * Rough estimate (4 characters per token) used only when a provider never reported usage, for
 * instance when the client disconnected before the final usage chunk. The result is always
 * flagged `estimated`, so it can be told apart from billed figures downstream. No cache read or
 * write is assumed.
 */
export function estimateUsage(input: readonly ChatMessage[], outputText: string): Usage {
  const inputChars = input.reduce((sum, message) => sum + messageChars(message), 0);
  return {
    inputTokens: Math.ceil(inputChars / 4),
    cachedInputTokens: 0,
    cacheWriteInputTokens: 0,
    outputTokens: Math.ceil(outputText.length / 4),
    reasoningTokens: 0,
    estimated: true,
  };
}

function messageChars(message: ChatMessage): number {
  if (message.role !== 'assistant') return message.content.length;
  const toolChars = (message.toolCalls ?? []).reduce((sum, call) => sum + call.name.length + call.arguments.length, 0);
  return message.content.length + toolChars;
}
