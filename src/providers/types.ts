import type { ProviderEvent } from '../domain/events.js';
import type { ChatMessage, ToolSpec } from '../domain/messages.js';

/** One model call: the whole conversation so far, as the tool loop has built it. */
export interface ModelCall {
  providerModel: string;
  messages: readonly ChatMessage[];
  tools: readonly ToolSpec[];
  maxOutputTokens: number;
  extraParams: Readonly<Record<string, unknown>>;
}

/**
 * A provider adapter only translates: canonical request in, normalized events out, every failure
 * thrown as a ProviderError (including failures that happen mid-stream). It never writes to the
 * client, never retries and never bills: those are the orchestrator's and the HTTP layer's jobs.
 */
export interface ProviderAdapter {
  readonly provider: string;
  stream(call: ModelCall, signal: AbortSignal): AsyncIterable<ProviderEvent>;
}
