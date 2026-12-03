import type { Citation } from '../domain/events.js';
import type { ToolSpec } from '../domain/messages.js';
import type { CitationRegistry } from './citations.js';

export interface ToolContext {
  /** Aborts when the request is cancelled or the tool's own timeout expires. */
  signal: AbortSignal;
  /** Shared by every tool call of the request, so [n] markers stay unique across turns. */
  citations: CitationRegistry;
}

export interface ToolResult {
  /** Text handed to the model. */
  content: string;
  /** Sources this call referenced, with their request-wide numbers. */
  citations: Citation[];
}

export interface Tool {
  spec: ToolSpec;
  execute(args: Record<string, unknown>, context: ToolContext): Promise<ToolResult>;
}

/** Raised by a tool for bad arguments: the message is shown to the model so it can correct itself. */
export class ToolInputError extends Error {
  override readonly name = 'ToolInputError';
}
