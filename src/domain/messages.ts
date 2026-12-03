/**
 * Canonical conversation format. Every adapter converts from this shape to its provider's wire
 * format; nothing provider-specific leaks above the adapter layer except `continuation`, which is
 * opaque to everyone but the adapter that produced it.
 */

export interface ToolCall {
  /** Provider-issued id, or one minted by the gateway (see localToolCallId) when the provider has none. */
  id: string;
  name: string;
  /** Raw JSON text as streamed by the model. It may be invalid JSON: parsing happens at execution. */
  arguments: string;
}

export type ChatMessage =
  | { role: 'system'; content: string }
  | { role: 'user'; content: string }
  | {
      role: 'assistant';
      content: string;
      toolCalls?: ToolCall[];
      /**
       * Provider state that must be sent back verbatim on the next call of the same tool loop
       * (thinking blocks and their signatures, thought signatures, reasoning text). Only the adapter
       * that produced it can read it; the orchestrator just carries it.
       */
      continuation?: unknown;
    }
  | { role: 'tool'; toolCallId: string; name: string; content: string };

/** Tool definition as exposed to the model (JSON Schema parameters). */
export interface ToolSpec {
  name: string;
  description: string;
  parameters: Record<string, unknown>;
}

const LOCAL_ID_PREFIX = 'local_';

/**
 * Id for a tool call the provider returned without one (Gemini may). Unique within a request
 * (turn + position), so clients can pair tool events; adapters never send these ids upstream.
 */
export function localToolCallId(turn: number, index: number): string {
  return `${LOCAL_ID_PREFIX}${turn}_${index}`;
}

export function isLocalToolCallId(id: string): boolean {
  return id.startsWith(LOCAL_ID_PREFIX);
}
