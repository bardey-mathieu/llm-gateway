import { readFile } from 'node:fs/promises';
import { z } from 'zod';

/**
 * Catalog file format (see config/models.json). Prices are integers in micro-USD per million
 * tokens: a float such as 0.15 (USD per million) turns into 150000 and never rounds wrong.
 */

const providerSchema = z.discriminatedUnion('kind', [
  z.object({
    kind: z.literal('openai-compatible'),
    baseUrl: z.url().optional(),
    apiKeyEnv: z.string().min(1),
    maxTokensField: z.enum(['max_completion_tokens', 'max_tokens']).default('max_completion_tokens'),
  }),
  /** OpenAI's own API. Needed for function tools on its recent reasoning models. */
  z.object({ kind: z.literal('openai-responses'), baseUrl: z.url().optional(), apiKeyEnv: z.string().min(1) }),
  z.object({ kind: z.literal('anthropic'), baseUrl: z.url().optional(), apiKeyEnv: z.string().min(1) }),
  z.object({ kind: z.literal('google'), baseUrl: z.url().optional(), apiKeyEnv: z.string().min(1) }),
  z.object({ kind: z.literal('fake') }),
]);

const modelSchema = z.object({
  provider: z.string().min(1),
  /** Model id on the provider side. The gateway id (the record key) is what clients use. */
  providerModel: z.string().min(1),
  pricing: z.object({
    // Capped at 1,000 USD per million tokens: a mis-scaled price (USD per token, or a forgotten
    // conversion to micro-USD) fails at startup instead of billing absurd amounts.
    inputMicroUsdPerMTok: z.int().nonnegative().max(1_000_000_000),
    /** Input read from the provider's prompt cache. Absent: billed as regular input. */
    cachedInputMicroUsdPerMTok: z.int().nonnegative().max(1_000_000_000).optional(),
    /** Input written to the provider's prompt cache. Absent: billed as regular input. */
    cacheWriteMicroUsdPerMTok: z.int().nonnegative().max(1_000_000_000).optional(),
    outputMicroUsdPerMTok: z.int().nonnegative().max(1_000_000_000),
  }),
  maxOutputTokens: z.int().positive(),
  /** Whether server-side tools are offered to this model. */
  tools: z.boolean().default(true),
  /**
   * Send the adapter's continuation state (reasoning, signatures) back on the next tool-loop call.
   * Required by providers that validate it, rejected by some OpenAI-compatible ones: per model.
   */
  replayContinuation: z.boolean().default(true),
  /** Extra request parameters merged into the provider call (e.g. a thinking budget). */
  extraParams: z.record(z.string(), z.unknown()).default({}),
  /**
   * Overrides FIRST_EVENT_TIMEOUT_MS for this model. Reasoning models may stream nothing while they
   * think: a timeout shorter than their thinking time would cut, retry and bill legitimate calls.
   */
  firstEventTimeoutMs: z.int().positive().optional(),
  /** Models tried, in order, when this one fails before the first token. Ids or aliases. */
  fallbacks: z.array(z.string().min(1)).default([]),
});

const scheduledAliasSchema = z.object({
  from: z.string().min(1),
  to: z.string().min(1),
  /** UTC instant from which `from` resolves to `to`. */
  at: z.iso.datetime({ offset: true }),
});

export const catalogSchema = z.object({
  providers: z.record(z.string().min(1), providerSchema),
  models: z.record(z.string().min(1), modelSchema),
  aliases: z
    .object({
      permanent: z.record(z.string().min(1), z.string().min(1)).default({}),
      scheduled: z.array(scheduledAliasSchema).default([]),
    })
    .default({ permanent: {}, scheduled: [] }),
});

export type Catalog = z.infer<typeof catalogSchema>;
export type CatalogInput = z.input<typeof catalogSchema>;
export type ProviderConfig = Catalog['providers'][string];

export async function loadCatalog(path: string): Promise<Catalog> {
  const raw: unknown = JSON.parse(await readFile(path, 'utf8'));
  const parsed = catalogSchema.safeParse(raw);
  if (!parsed.success) throw new Error(`invalid model catalog ${path}: ${z.prettifyError(parsed.error)}`);
  return parsed.data;
}
