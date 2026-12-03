import { z } from 'zod';
import type { ApiKeyEntry } from './http/auth.js';

const apiKeysSchema = z
  .string()
  .min(1)
  .transform((value, ctx): ApiKeyEntry[] => {
    const entries: ApiKeyEntry[] = [];
    for (const item of value
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)) {
      const match = /^([A-Za-z0-9_.-]+):([0-9a-f]{64})$/.exec(item);
      if (!match?.[1] || !match[2]) {
        // The value is a hash, but say nothing about it in the error anyway.
        ctx.addIssue({ code: 'custom', message: 'each entry must be <id>:<sha256 hex of the key>' });
        return z.NEVER;
      }
      entries.push({ id: match[1], sha256: match[2] });
    }
    return entries;
  });

const ms = (fallback: number) => z.coerce.number().int().positive().default(fallback);

const envSchema = z
  .object({
    PORT: z.coerce.number().int().min(1).max(65_535).default(8080),
    HOST: z.string().default('0.0.0.0'),
    LOG_LEVEL: z.enum(['fatal', 'error', 'warn', 'info', 'debug', 'trace', 'silent']).default('info'),
    MODELS_FILE: z.string().min(1).default('config/models.json'),
    API_KEYS: apiKeysSchema,
    RATE_LIMIT_PER_MINUTE: z.coerce.number().int().positive().default(60),
    REQUEST_TIMEOUT_MS: ms(120_000),
    FIRST_EVENT_TIMEOUT_MS: ms(20_000),
    TOOL_TIMEOUT_MS: ms(15_000),
    MAX_TOOL_TURNS: z.coerce.number().int().min(0).max(20).default(4),
    MAX_ATTEMPTS_PER_MODEL: z.coerce.number().int().min(1).max(5).default(2),
    BACKOFF_BASE_MS: ms(250),
    BACKOFF_MAX_MS: ms(4_000),
    SSE_HEARTBEAT_MS: ms(15_000),
    /** Time given to running requests on SIGTERM before they are aborted (Cloud Run allows ~10 s). */
    SHUTDOWN_GRACE_MS: ms(8_000),
  })
  .refine((config) => config.BACKOFF_MAX_MS >= config.BACKOFF_BASE_MS, {
    message: 'BACKOFF_MAX_MS must be at least BACKOFF_BASE_MS',
    path: ['BACKOFF_MAX_MS'],
  });

export type Config = z.infer<typeof envSchema> & {
  /** Provider API keys are named by the catalog (`apiKeyEnv`), so they are looked up by name. */
  secret(name: string): string | undefined;
};

/**
 * The only place that reads the environment. Everything else receives typed values, which keeps
 * modules importable (and testable) without any variable set.
 */
export function loadConfig(env: Readonly<Record<string, string | undefined>>): Config {
  const parsed = envSchema.safeParse(env);
  if (!parsed.success) throw new Error(`invalid configuration:\n${z.prettifyError(parsed.error)}`);
  return { ...parsed.data, secret: (name) => env[name] || undefined };
}
