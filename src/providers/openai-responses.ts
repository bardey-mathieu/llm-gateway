import OpenAI from 'openai';
import type {
  FunctionTool,
  Response,
  ResponseInputItem,
  ResponseOutputItem,
  ResponseStreamEvent,
  ResponseUsage,
} from 'openai/resources/responses/responses';
import type { ErrorKind } from '../domain/errors.js';
import type { FinishReason, ProviderEvent } from '../domain/events.js';
import type { ChatMessage, ToolSpec } from '../domain/messages.js';
import type { Usage } from '../domain/usage.js';
import { type KindRefiner, guardStream } from './classify.js';
import { refineOpenAI } from './openai-compatible.js';
import type { ModelCall, ProviderAdapter } from './types.js';

/**
 * OpenAI Responses API adapter. Recent OpenAI reasoning models refuse function tools on Chat
 * Completions (HTTP 400, "use /v1/responses"), so tools with reasoning need this API. The Chat
 * Completions adapter stays for the providers that clone that API.
 *
 * The gateway is stateless (the client sends the history), so every call runs with `store: false`:
 * nothing is stored for later retrieval through the API, and `previous_response_id` is never used. The reasoning of a
 * tool-loop turn then has to travel back with the history, as encrypted reasoning items.
 */

/**
 * Continuation state: the turn's output items exactly as received (reasoning items with their
 * `encrypted_content`, messages, function calls), in order. Sending a turn's output back verbatim
 * is the documented way to keep its reasoning across a stateless tool loop; rebuilding it would
 * lose the reasoning items, or pair a function call with the wrong one.
 */
interface ResponsesContinuation {
  items: ResponseOutputItem[];
}

function isResponsesContinuation(value: unknown): value is ResponsesContinuation {
  return Array.isArray((value as ResponsesContinuation | undefined)?.items);
}

export function toResponsesInput(messages: readonly ChatMessage[]): ResponseInputItem[] {
  const input: ResponseInputItem[] = [];
  for (const message of messages) {
    switch (message.role) {
      case 'system':
      case 'user':
        input.push({ role: message.role, content: message.content });
        break;
      case 'tool':
        input.push({ type: 'function_call_output', call_id: message.toolCallId, output: message.content });
        break;
      case 'assistant':
        if (isResponsesContinuation(message.continuation)) {
          // Output items are valid input items: the API documents this round trip.
          input.push(...(message.continuation.items as ResponseInputItem[]));
          break;
        }
        // No continuation (a client-sent turn, or replay switched off): rebuild from the canonical
        // form. Function calls go without their item id, which would require their reasoning item.
        if (message.content) input.push({ role: 'assistant', content: message.content });
        for (const call of message.toolCalls ?? []) {
          input.push({ type: 'function_call', call_id: call.id, name: call.name, arguments: call.arguments });
        }
        break;
    }
  }
  return input;
}

export function toResponsesTools(tools: readonly ToolSpec[]): FunctionTool[] {
  // Not strict: strict mode constrains the JSON Schema (every property required, no open objects),
  // which tool specs written for the other providers do not have to follow.
  return tools.map((tool) => ({
    type: 'function',
    name: tool.name,
    description: tool.description,
    parameters: tool.parameters,
    strict: false,
  }));
}

/** Input totals include cache hits and writes, as on Chat Completions; output includes reasoning. */
function toUsage(usage: ResponseUsage): Usage {
  return {
    inputTokens: usage.input_tokens,
    cachedInputTokens: usage.input_tokens_details?.cached_tokens ?? 0,
    cacheWriteInputTokens: usage.input_tokens_details?.cache_write_tokens ?? 0,
    outputTokens: usage.output_tokens,
    reasoningTokens: usage.output_tokens_details?.reasoning_tokens ?? 0,
    estimated: false,
  };
}

function finishOf(response: Response, calledTools: boolean): FinishReason {
  if (response.status === 'incomplete') {
    const reason = response.incomplete_details?.reason;
    if (reason === 'content_filter') return 'content_filter';
    return 'length';
  }
  return calledTools ? 'tool_calls' : 'stop';
}

/** Pure translation of a Responses stream; unit-tested on the SDK's event shapes. */
export async function* translateResponsesStream(
  events: AsyncIterable<ResponseStreamEvent>,
): AsyncGenerator<ProviderEvent> {
  const items: ResponseOutputItem[] = [];
  // Function calls are keyed by output_index, unique within the response: reasoning and message
  // items share the index space, so the indexes are not contiguous. The orchestrator sorts them.
  const argumentsSeen = new Set<number>();
  let calledTools = false;
  let summaryPart: string | undefined;
  for await (const event of events) {
    switch (event.type) {
      case 'response.output_text.delta':
      case 'response.refusal.delta':
        // A refusal is the model's answer to the user: shown as text, like any other answer.
        if (event.delta) yield { type: 'text', text: event.delta };
        break;
      case 'response.reasoning_summary_text.delta': {
        if (!event.delta) break;
        // A summary comes in parts, each opening with its own title: keep them apart.
        const part = `${event.output_index}:${event.summary_index}`;
        const separator = summaryPart !== undefined && summaryPart !== part ? '\n\n' : '';
        summaryPart = part;
        yield { type: 'reasoning', text: separator + event.delta };
        break;
      }
      case 'response.reasoning_text.delta':
        if (event.delta) yield { type: 'reasoning', text: event.delta };
        break;
      case 'response.output_item.added':
        if (event.item.type === 'function_call') {
          calledTools = true;
          yield { type: 'tool_call_delta', index: event.output_index, id: event.item.call_id, name: event.item.name };
        }
        break;
      case 'response.function_call_arguments.delta':
        if (event.delta) {
          argumentsSeen.add(event.output_index);
          yield { type: 'tool_call_delta', index: event.output_index, argumentsDelta: event.delta };
        }
        break;
      case 'response.output_item.done':
        // The `added` event may carry an incomplete item (encrypted reasoning in particular): only
        // the `done` item is kept for replay.
        items.push(event.item);
        if (event.item.type === 'function_call' && !argumentsSeen.has(event.output_index) && event.item.arguments) {
          // Arguments that came whole, without deltas.
          yield { type: 'tool_call_delta', index: event.output_index, argumentsDelta: event.item.arguments };
        }
        break;
      case 'response.completed':
      case 'response.incomplete':
        if (event.response.usage) yield { type: 'usage', usage: toUsage(event.response.usage) };
        if (items.length > 0) yield { type: 'continuation', state: { items } satisfies ResponsesContinuation };
        yield { type: 'finish', reason: finishOf(event.response, calledTools) };
        return;
      case 'response.failed': {
        // A failed response still reports what it consumed.
        if (event.response.usage) yield { type: 'usage', usage: toUsage(event.response.usage) };
        const error = event.response.error;
        // No HTTP response here, hence no request id header: the response id is what OpenAI
        // support can trace. APIError takes its message from the error body, so it goes there.
        const message = `${error?.message ?? 'response failed'} (response ${event.response.id})`;
        throw new OpenAI.APIError(undefined, { ...error, message }, message, undefined);
      }
      default:
        // Lifecycle events (created, in_progress, content parts, *.done) carry nothing new.
        break;
    }
  }
}

/** Codes of failed responses and of `error` events, which come without an HTTP status. */
const STREAM_ERROR_KINDS: Readonly<Record<string, ErrorKind>> = {
  server_error: 'server',
  rate_limit_exceeded: 'rate_limit',
  vector_store_timeout: 'timeout',
};

export const refineOpenAIResponses: KindRefiner = (error, fields) => {
  const kind = refineOpenAI(error, fields);
  if (kind) return kind;
  // Only API errors without a status: a transport failure that happens to carry a string `code`
  // must stay a network error.
  if (!(error instanceof OpenAI.APIError) || fields.status !== undefined || typeof fields.code !== 'string') {
    return undefined;
  }
  return STREAM_ERROR_KINDS[fields.code] ?? 'invalid_request';
};

export interface OpenAIResponsesOptions {
  provider: string;
  apiKey: string;
  baseUrl?: string | undefined;
}

export function createOpenAIResponsesAdapter(options: OpenAIResponsesOptions): ProviderAdapter {
  const client = new OpenAI({
    apiKey: options.apiKey,
    ...(options.baseUrl && { baseURL: options.baseUrl }),
    // The gateway owns retries (and failover): SDK retries would multiply attempts and latency.
    maxRetries: 0,
  });
  return {
    provider: options.provider,
    stream(call: ModelCall, signal: AbortSignal) {
      return guardStream(
        options.provider,
        signal,
        async () => {
          const stream = await client.responses.create(
            {
              // First, so that configuration (a reasoning effort, a summary) never overrides the rest.
              ...call.extraParams,
              model: call.providerModel,
              input: toResponsesInput(call.messages),
              max_output_tokens: call.maxOutputTokens,
              ...(call.tools.length > 0 && { tools: toResponsesTools(call.tools) }),
              store: false,
              // Needed to replay reasoning with `store: false`.
              include: ['reasoning.encrypted_content'],
              stream: true,
            },
            { signal },
          );
          return translateResponsesStream(stream);
        },
        refineOpenAIResponses,
      );
    },
  };
}
