import OpenAI from 'openai';
import type {
  ChatCompletionChunk,
  ChatCompletionFunctionTool,
  ChatCompletionMessageParam,
} from 'openai/resources/chat/completions';
import type { FinishReason, ProviderEvent } from '../domain/events.js';
import type { ChatMessage, ToolSpec } from '../domain/messages.js';
import { type KindRefiner, guardStream } from './classify.js';
import type { ModelCall, ProviderAdapter } from './types.js';

/**
 * Chat Completions adapter. It also serves the providers that clone this API (DeepSeek, Together,
 * xAI, local servers): only `baseUrl` and the API key change.
 */

/** Continuation state: the reasoning text some compatible providers want back during a tool loop. */
interface OpenAIContinuation {
  reasoningContent: string;
}

function isOpenAIContinuation(value: unknown): value is OpenAIContinuation {
  return typeof (value as OpenAIContinuation | undefined)?.reasoningContent === 'string';
}

export function toOpenAIMessages(messages: readonly ChatMessage[]): ChatCompletionMessageParam[] {
  return messages.map((message): ChatCompletionMessageParam => {
    switch (message.role) {
      case 'system':
      case 'user':
        return { role: message.role, content: message.content };
      case 'tool':
        return { role: 'tool', tool_call_id: message.toolCallId, content: message.content };
      case 'assistant': {
        const toolCalls = message.toolCalls ?? [];
        const param: ChatCompletionMessageParam = {
          role: 'assistant',
          // null, not "", when the turn only called tools: some compatible servers reject "".
          content: message.content === '' && toolCalls.length > 0 ? null : message.content,
          ...(toolCalls.length > 0 && {
            tool_calls: toolCalls.map((call) => ({
              id: call.id,
              type: 'function' as const,
              function: { name: call.name, arguments: call.arguments },
            })),
          }),
        };
        // `reasoning_content` is not part of OpenAI's schema: providers that emit it during a tool
        // loop answer HTTP 400 on the next call if it is missing, others reject it if present.
        // Hence the per-model `replayContinuation` switch (the orchestrator drops the state when off).
        if (isOpenAIContinuation(message.continuation)) {
          return { ...param, reasoning_content: message.continuation.reasoningContent } as ChatCompletionMessageParam;
        }
        return param;
      }
    }
  });
}

export function toOpenAITools(tools: readonly ToolSpec[]): ChatCompletionFunctionTool[] {
  return tools.map((tool) => ({
    type: 'function',
    function: { name: tool.name, description: tool.description, parameters: tool.parameters },
  }));
}

const FINISH: Readonly<Record<string, FinishReason>> = {
  stop: 'stop',
  length: 'length',
  tool_calls: 'tool_calls',
  function_call: 'tool_calls',
  content_filter: 'content_filter',
};

/**
 * Cache hits, included in prompt_tokens on both sides. OpenAI reports them in
 * `prompt_tokens_details.cached_tokens`; DeepSeek, outside OpenAI's schema, in
 * `prompt_cache_hit_tokens` (with `prompt_cache_miss_tokens` for the rest).
 */
function cachedPromptTokens(usage: NonNullable<ChatCompletionChunk['usage']>): number {
  const deepSeek = (usage as { prompt_cache_hit_tokens?: unknown }).prompt_cache_hit_tokens;
  return usage.prompt_tokens_details?.cached_tokens ?? (typeof deepSeek === 'number' ? deepSeek : 0);
}

/** Pure translation of a Chat Completions stream; unit-tested on recorded chunk shapes. */
export async function* translateOpenAIStream(
  chunks: AsyncIterable<ChatCompletionChunk>,
): AsyncGenerator<ProviderEvent> {
  let reasoning = '';
  // Not `break` on finish_reason: with `include_usage`, usage arrives in one more chunk whose
  // `choices` is empty. Stopping at finish_reason silently loses the billed token counts.
  for await (const chunk of chunks) {
    if (chunk.usage) {
      yield {
        type: 'usage',
        usage: {
          inputTokens: chunk.usage.prompt_tokens,
          cachedInputTokens: cachedPromptTokens(chunk.usage),
          // Written to cache, billed 1.25x on GPT-5.6 and later (implicit caching is on by default).
          cacheWriteInputTokens: chunk.usage.prompt_tokens_details?.cache_write_tokens ?? 0,
          outputTokens: chunk.usage.completion_tokens,
          reasoningTokens: chunk.usage.completion_tokens_details?.reasoning_tokens ?? 0,
          estimated: false,
        },
      };
    }
    // Optional chaining: some compatible servers omit `choices` on the usage chunk.
    const choice = chunk.choices?.[0];
    if (!choice) continue;
    const delta = choice.delta as ChatCompletionChunk.Choice.Delta & { reasoning_content?: string | null };
    if (delta.reasoning_content) {
      reasoning += delta.reasoning_content;
      yield { type: 'reasoning', text: delta.reasoning_content };
    }
    if (delta.content) yield { type: 'text', text: delta.content };
    for (const call of delta.tool_calls ?? []) {
      yield {
        type: 'tool_call_delta',
        index: call.index,
        ...(call.id && { id: call.id }),
        ...(call.function?.name && { name: call.function.name }),
        ...(call.function?.arguments && { argumentsDelta: call.function.arguments }),
      };
    }
    if (choice.finish_reason) yield { type: 'finish', reason: FINISH[choice.finish_reason] ?? 'stop' };
  }
  if (reasoning) yield { type: 'continuation', state: { reasoningContent: reasoning } satisfies OpenAIContinuation };
}

/** Error fields OpenAI puts in the body, including for errors sent mid-stream (no HTTP status then). */
export const refineOpenAI: KindRefiner = (error, fields) => {
  if (error instanceof OpenAI.APIConnectionTimeoutError) return 'timeout';
  if (error instanceof OpenAI.APIConnectionError) return 'network';
  // 429 covers both "slow down" and "out of credits"; only the code tells them apart.
  if (fields.code === 'insufficient_quota') return 'quota_exhausted';
  if (fields.status === undefined && fields.type === 'server_error') return 'server';
  return undefined;
};

export interface OpenAICompatibleOptions {
  provider: string;
  apiKey: string;
  baseUrl?: string | undefined;
  /**
   * OpenAI's reasoning models only accept `max_completion_tokens`; several compatible servers only
   * know the older `max_tokens`.
   */
  maxTokensField?: 'max_completion_tokens' | 'max_tokens' | undefined;
}

export function createOpenAICompatibleAdapter(options: OpenAICompatibleOptions): ProviderAdapter {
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
          const stream = await client.chat.completions.create(
            {
              // First, so that configuration can never override the fields below.
              ...call.extraParams,
              model: call.providerModel,
              messages: toOpenAIMessages(call.messages),
              [options.maxTokensField ?? 'max_completion_tokens']: call.maxOutputTokens,
              ...(call.tools.length > 0 && { tools: toOpenAITools(call.tools) }),
              stream: true,
              stream_options: { include_usage: true },
            },
            { signal },
          );
          return translateOpenAIStream(stream);
        },
        refineOpenAI,
      );
    },
  };
}
