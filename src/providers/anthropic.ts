import Anthropic from '@anthropic-ai/sdk';
import type {
  ContentBlockParam,
  MessageParam,
  RawMessageStreamEvent,
  RedactedThinkingBlockParam,
  StopReason,
  ThinkingBlockParam,
  Tool,
  ToolResultBlockParam,
} from '@anthropic-ai/sdk/resources/messages';
import type { FinishReason, ProviderEvent } from '../domain/events.js';
import type { ChatMessage, ToolSpec } from '../domain/messages.js';
import { type KindRefiner, guardStream } from './classify.js';
import { parseToolArguments } from './tool-arguments.js';
import type { ModelCall, ProviderAdapter } from './types.js';

/**
 * Continuation state: the thinking blocks of the turn, signatures included. With extended thinking,
 * the API rejects a tool-loop call whose previous assistant turn lost them.
 */
interface AnthropicContinuation {
  thinkingBlocks: Array<ThinkingBlockParam | RedactedThinkingBlockParam>;
}

function isAnthropicContinuation(value: unknown): value is AnthropicContinuation {
  return Array.isArray((value as AnthropicContinuation | undefined)?.thinkingBlocks);
}

export interface AnthropicRequest {
  system?: string;
  messages: MessageParam[];
}

export function toAnthropicRequest(messages: readonly ChatMessage[]): AnthropicRequest {
  const system = messages
    .filter((m) => m.role === 'system')
    .map((m) => m.content)
    .join('\n\n');
  const out: MessageParam[] = [];

  for (const message of messages) {
    switch (message.role) {
      case 'system':
        break;
      case 'user':
        out.push({ role: 'user', content: message.content });
        break;
      case 'assistant': {
        const blocks: ContentBlockParam[] = [];
        if (isAnthropicContinuation(message.continuation)) blocks.push(...message.continuation.thinkingBlocks);
        // The API rejects empty text blocks.
        if (message.content !== '') blocks.push({ type: 'text', text: message.content });
        for (const call of message.toolCalls ?? []) {
          blocks.push({
            type: 'tool_use',
            id: call.id,
            name: call.name,
            input: parseToolArguments(call.arguments) ?? {},
          });
        }
        if (blocks.length > 0) out.push({ role: 'assistant', content: blocks });
        break;
      }
      case 'tool': {
        // All results of one assistant turn must sit in a single user message right after it.
        const block: ToolResultBlockParam = {
          type: 'tool_result',
          tool_use_id: message.toolCallId,
          content: message.content,
        };
        const previous = out.at(-1);
        if (
          previous?.role === 'user' &&
          Array.isArray(previous.content) &&
          previous.content[0]?.type === 'tool_result'
        ) {
          previous.content.push(block);
        } else {
          out.push({ role: 'user', content: [block] });
        }
        break;
      }
    }
  }
  return { ...(system && { system }), messages: out };
}

export function toAnthropicTools(tools: readonly ToolSpec[]): Tool[] {
  return tools.map((tool) => ({
    name: tool.name,
    description: tool.description,
    input_schema: tool.parameters as Tool.InputSchema,
  }));
}

const FINISH: Readonly<Record<StopReason, FinishReason>> = {
  end_turn: 'stop',
  stop_sequence: 'stop',
  // Only produced by server-side tools, which this gateway does not enable.
  pause_turn: 'stop',
  max_tokens: 'length',
  model_context_window_exceeded: 'length',
  tool_use: 'tool_calls',
  refusal: 'content_filter',
};

/** Pure translation of a Messages stream; unit-tested on recorded event shapes. */
export async function* translateAnthropicStream(
  events: AsyncIterable<RawMessageStreamEvent>,
): AsyncGenerator<ProviderEvent> {
  let inputTokens = 0;
  let cachedInputTokens = 0;
  let cacheWriteInputTokens = 0;
  let outputTokens: number;
  let stopReason: StopReason | null = null;
  /** Content block index -> tool call ordinal (tool calls are numbered from 0, like OpenAI's). */
  const toolOrdinals = new Map<number, number>();
  const thinkingBlocks: AnthropicContinuation['thinkingBlocks'] = [];
  let openThinking: ThinkingBlockParam | undefined;

  for await (const event of events) {
    switch (event.type) {
      case 'message_start': {
        // Anthropic reports cache reads and cache writes apart from input_tokens; the canonical
        // input total includes them. The gateway sends no cache_control by itself, so these stay 0
        // unless a model's extraParams enable caching. One write price per model: writes with the
        // 1-hour TTL, dearer than the default 5-minute one, are billed at that price.
        const usage = event.message.usage;
        cachedInputTokens = usage.cache_read_input_tokens ?? 0;
        cacheWriteInputTokens = usage.cache_creation_input_tokens ?? 0;
        inputTokens = usage.input_tokens + cacheWriteInputTokens + cachedInputTokens;
        outputTokens = usage.output_tokens;
        // Sent right away: if the stream is cut, the exact input count is still known.
        yield usageEvent(inputTokens, cachedInputTokens, cacheWriteInputTokens, outputTokens);
        break;
      }
      case 'content_block_start': {
        const block = event.content_block;
        if (block.type === 'text' && block.text) yield { type: 'text', text: block.text };
        if (block.type === 'tool_use') {
          const ordinal = toolOrdinals.size;
          toolOrdinals.set(event.index, ordinal);
          yield { type: 'tool_call_delta', index: ordinal, id: block.id, name: block.name };
        }
        if (block.type === 'thinking')
          openThinking = { type: 'thinking', thinking: block.thinking, signature: block.signature };
        if (block.type === 'redacted_thinking') thinkingBlocks.push({ type: 'redacted_thinking', data: block.data });
        break;
      }
      case 'content_block_delta': {
        const delta = event.delta;
        if (delta.type === 'text_delta') yield { type: 'text', text: delta.text };
        if (delta.type === 'input_json_delta') {
          const ordinal = toolOrdinals.get(event.index);
          if (ordinal !== undefined)
            yield { type: 'tool_call_delta', index: ordinal, argumentsDelta: delta.partial_json };
        }
        if (delta.type === 'thinking_delta' && openThinking) {
          openThinking.thinking += delta.thinking;
          yield { type: 'reasoning', text: delta.thinking };
        }
        if (delta.type === 'signature_delta' && openThinking) openThinking.signature += delta.signature;
        break;
      }
      case 'content_block_stop':
        if (openThinking) {
          thinkingBlocks.push(openThinking);
          openThinking = undefined;
        }
        break;
      case 'message_delta':
        // Cumulative for the message, not an increment.
        outputTokens = event.usage.output_tokens;
        if (event.delta.stop_reason) stopReason = event.delta.stop_reason;
        yield usageEvent(inputTokens, cachedInputTokens, cacheWriteInputTokens, outputTokens);
        break;
      case 'message_stop':
        break;
    }
  }

  if (stopReason) yield { type: 'finish', reason: FINISH[stopReason] ?? 'stop' };
  if (thinkingBlocks.length > 0) {
    yield { type: 'continuation', state: { thinkingBlocks } satisfies AnthropicContinuation };
  }
}

/** Anthropic counts thinking inside output_tokens and does not report it apart. */
function usageEvent(
  inputTokens: number,
  cachedInputTokens: number,
  cacheWriteInputTokens: number,
  outputTokens: number,
): ProviderEvent {
  return {
    type: 'usage',
    usage: {
      inputTokens,
      cachedInputTokens,
      cacheWriteInputTokens,
      outputTokens,
      reasoningTokens: 0,
      estimated: false,
    },
  };
}

export const refineAnthropic: KindRefiner = (error, fields) => {
  if (error instanceof Anthropic.APIConnectionTimeoutError) return 'timeout';
  if (error instanceof Anthropic.APIConnectionError) return 'network';
  // Errors sent mid-stream have no HTTP status, only the body's error type.
  switch (fields.type) {
    case 'overloaded_error':
      return 'overloaded';
    case 'rate_limit_error':
      return 'rate_limit';
    case 'api_error':
      return 'server';
    case 'timeout_error':
      return 'timeout';
    case 'billing_error':
      return 'quota_exhausted';
    case 'not_found_error':
      return 'model_unavailable';
    case 'authentication_error':
    case 'permission_error':
      return 'auth';
    case 'invalid_request_error':
      return isCreditExhausted(error) ? 'quota_exhausted' : undefined;
    default:
      return undefined;
  }
};

/**
 * The one place where the gateway reads error text, on purpose. An exhausted credit balance comes
 * back as a plain 400 `invalid_request_error`: no dedicated status or type, only the message says
 * so. Classified as a bad request, it would never fail over, on precisely the outage a fallback
 * chain exists for. The check is kept as narrow as possible: one provider, one status, one error
 * type, and the structured `error.message` field of the body (not a stringified exception).
 */
function isCreditExhausted(error: unknown): boolean {
  if (!(error instanceof Anthropic.APIError) || error.status !== 400) return false;
  return /credit balance/i.test(error.apiMessage ?? '');
}

export interface AnthropicOptions {
  provider: string;
  apiKey: string;
  baseUrl?: string | undefined;
}

export function createAnthropicAdapter(options: AnthropicOptions): ProviderAdapter {
  const client = new Anthropic({
    apiKey: options.apiKey,
    ...(options.baseUrl && { baseURL: options.baseUrl }),
    // The gateway owns retries and failover.
    maxRetries: 0,
  });
  return {
    provider: options.provider,
    stream(call: ModelCall, signal: AbortSignal) {
      return guardStream(
        options.provider,
        signal,
        async () => {
          const request = toAnthropicRequest(call.messages);
          const stream = await client.messages.create(
            {
              ...call.extraParams,
              model: call.providerModel,
              max_tokens: call.maxOutputTokens,
              ...request,
              ...(call.tools.length > 0 && { tools: toAnthropicTools(call.tools) }),
              stream: true,
            },
            { signal },
          );
          return translateAnthropicStream(stream);
        },
        refineAnthropic,
      );
    },
  };
}
