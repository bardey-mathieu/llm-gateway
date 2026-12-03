import type { PublicErrorCode } from './errors.js';
import type { Usage } from './usage.js';

export type FinishReason = 'stop' | 'length' | 'tool_calls' | 'content_filter';

/**
 * What an adapter yields for one model call. Tool calls arrive as deltas keyed by `index`
 * (OpenAI-style); adapters whose provider sends whole calls emit a single delta per call, so the
 * orchestrator has one accumulation path for every provider.
 */
export type ProviderEvent =
  | { type: 'text'; text: string }
  | { type: 'reasoning'; text: string }
  | { type: 'tool_call_delta'; index: number; id?: string; name?: string; argumentsDelta?: string }
  | { type: 'finish'; reason: FinishReason }
  /**
   * Usage of the call so far. May come several times (running totals: the last one wins) and after
   * `finish` (OpenAI sends usage in a trailing chunk): the stream is read to its end.
   */
  | { type: 'usage'; usage: Usage }
  /** Opaque state to send back on the next call of the tool loop (see ChatMessage.continuation). */
  | { type: 'continuation'; state: unknown };

export interface Citation {
  n: number;
  url: string;
  title: string;
}

/** Version of the SSE contract below. Bumped on any breaking change to event names or payloads. */
export const PROTOCOL_VERSION = 1;

/**
 * What the gateway sends to its client, in order: `meta`, then any number of content and tool
 * events, then `usage`, then exactly one terminal event (`done` or `error`).
 */
export type GatewayEvent =
  | { type: 'meta'; requestId: string; protocol: number }
  | { type: 'fallback'; from: string; to: string; reason: string }
  | { type: 'text_delta'; text: string }
  | { type: 'reasoning_delta'; text: string }
  | { type: 'tool_started'; callId: string; name: string }
  | { type: 'tool_finished'; callId: string; name: string; ok: boolean; citations: Citation[] }
  | { type: 'usage'; model: string; usage: Usage; costMicroUsd: number }
  | { type: 'done'; finishReason: FinishReason | 'tool_limit' }
  | { type: 'error'; code: PublicErrorCode; message: string };
