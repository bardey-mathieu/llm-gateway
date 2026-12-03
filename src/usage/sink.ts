import type { PublicErrorCode } from '../domain/errors.js';
import type { Usage } from '../domain/usage.js';
import type { Logger } from '../logger.js';

export interface UsageRecord {
  requestId: string;
  keyId: string;
  model: string;
  status: 'completed' | 'failed' | 'cancelled';
  finishReason?: string;
  errorCode?: PublicErrorCode;
  usage: Usage;
  costMicroUsd: number;
  durationMs: number;
}

/**
 * Where usage goes (billing, quotas, analytics). Called exactly once per request, including
 * cancelled and failed ones, which still cost tokens. Synchronous and must not throw: an
 * implementation that writes to a database buffers and retries on its own.
 */
export interface UsageSink {
  record(record: UsageRecord): void;
}

/** Structured log line per request; a log-based metric or export can aggregate it. */
export function createLogUsageSink(logger: Logger): UsageSink {
  return { record: (record) => logger.info({ usage: record }, 'request usage') };
}
