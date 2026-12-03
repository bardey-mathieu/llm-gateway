import Anthropic from '@anthropic-ai/sdk';
import type { RawMessageStreamEvent } from '@anthropic-ai/sdk/resources/messages';
import { ApiError } from '@google/genai';
import OpenAI from 'openai';
import type { ChatCompletionChunk } from 'openai/resources/chat/completions';
import { describe, expect, it } from 'vitest';
import { ProviderError } from '../src/domain/errors.js';
import type { ChatMessage } from '../src/domain/messages.js';
import { refineAnthropic, toAnthropicRequest, translateAnthropicStream } from '../src/providers/anthropic.js';
import { classifyError, guardStream } from '../src/providers/classify.js';
import { refineGoogle, toGoogleRequest, translateGoogleStream } from '../src/providers/google.js';
import { refineOpenAI, toOpenAIMessages, translateOpenAIStream } from '../src/providers/openai-compatible.js';
import { parseToolArguments } from '../src/providers/tool-arguments.js';
import { collect, fromArray } from './helpers.js';

const live = new AbortController().signal;

function chunk(choice: Partial<ChatCompletionChunk.Choice> | null, extra: Partial<ChatCompletionChunk> = {}) {
  return {
    id: 'c',
    object: 'chat.completion.chunk',
    created: 0,
    model: 'm',
    choices: choice ? [{ index: 0, delta: {}, finish_reason: null, ...choice }] : [],
    ...extra,
  } as ChatCompletionChunk;
}

describe('OpenAI-compatible adapter', () => {
  it('translates text, fragmented tool calls, finish and a trailing usage chunk', async () => {
    const events = await collect(
      translateOpenAIStream(
        fromArray([
          chunk({ delta: { role: 'assistant', content: 'Hi' } }),
          chunk({
            delta: {
              tool_calls: [
                { index: 0, id: 'call_1', type: 'function', function: { name: 'web_search', arguments: '' } },
              ],
            },
          }),
          chunk({ delta: { tool_calls: [{ index: 0, function: { arguments: '{"query":' } }] } }),
          chunk({ delta: { tool_calls: [{ index: 0, function: { arguments: '"x"}' } }] } }),
          chunk({ delta: {}, finish_reason: 'tool_calls' }),
          // With include_usage, usage comes after finish_reason, in a chunk without choices.
          chunk(null, {
            usage: {
              prompt_tokens: 12,
              completion_tokens: 30,
              total_tokens: 42,
              completion_tokens_details: { reasoning_tokens: 20 },
            },
          }),
        ]),
      ),
    );
    expect(events).toEqual([
      { type: 'text', text: 'Hi' },
      { type: 'tool_call_delta', index: 0, id: 'call_1', name: 'web_search' },
      { type: 'tool_call_delta', index: 0, argumentsDelta: '{"query":' },
      { type: 'tool_call_delta', index: 0, argumentsDelta: '"x"}' },
      { type: 'finish', reason: 'tool_calls' },
      {
        type: 'usage',
        usage: {
          inputTokens: 12,
          cachedInputTokens: 0,
          cacheWriteInputTokens: 0,
          outputTokens: 30,
          reasoningTokens: 20,
          estimated: false,
        },
      },
    ]);
  });

  it('collects reasoning_content into a continuation and replays it', async () => {
    const events = await collect(
      translateOpenAIStream(
        fromArray([
          chunk({ delta: { reasoning_content: 'step 1. ' } as ChatCompletionChunk.Choice.Delta }),
          chunk({ delta: { reasoning_content: 'step 2.' } as ChatCompletionChunk.Choice.Delta }),
          chunk({ delta: {}, finish_reason: 'stop' }),
        ]),
      ),
    );
    expect(events.at(-1)).toEqual({ type: 'continuation', state: { reasoningContent: 'step 1. step 2.' } });

    const messages = toOpenAIMessages([
      {
        role: 'assistant',
        content: '',
        toolCalls: [{ id: 'c1', name: 't', arguments: '{}' }],
        continuation: { reasoningContent: 'r' },
      },
      { role: 'tool', toolCallId: 'c1', name: 't', content: 'result' },
    ]);
    expect(messages[0]).toEqual({
      role: 'assistant',
      content: null,
      tool_calls: [{ id: 'c1', type: 'function', function: { name: 't', arguments: '{}' } }],
      reasoning_content: 'r',
    });
    expect(messages[1]).toEqual({ role: 'tool', tool_call_id: 'c1', content: 'result' });
  });

  it('classifies insufficient_quota apart from rate limiting, and SDK connection errors', () => {
    const quota = new OpenAI.RateLimitError(429, { code: 'insufficient_quota' }, 'quota', new Headers());
    expect(classifyError('openai', quota, live, refineOpenAI).kind).toBe('quota_exhausted');
    const limited = new OpenAI.RateLimitError(
      429,
      { code: 'rate_limit_exceeded' },
      'slow',
      new Headers({ 'retry-after': '2' }),
    );
    expect(classifyError('openai', limited, live, refineOpenAI)).toMatchObject({
      kind: 'rate_limit',
      retryAfterMs: 2000,
    });
    expect(classifyError('openai', new OpenAI.APIConnectionTimeoutError(), live, refineOpenAI).kind).toBe('timeout');
    expect(classifyError('openai', new OpenAI.APIConnectionError({ message: 'x' }), live, refineOpenAI).kind).toBe(
      'network',
    );
    // Error sent inside the stream: no HTTP status, only the body type.
    const midStream = new OpenAI.APIError(undefined, { type: 'server_error' }, 'boom', undefined);
    expect(classifyError('openai', midStream, live, refineOpenAI).kind).toBe('server');
  });
});

describe('Anthropic adapter', () => {
  it('translates thinking, text and a streamed tool_use, with cumulative usage', async () => {
    const events = await collect(
      translateAnthropicStream(
        fromArray([
          { type: 'message_start', message: { usage: { input_tokens: 25, output_tokens: 1 } } },
          { type: 'content_block_start', index: 0, content_block: { type: 'thinking', thinking: '', signature: '' } },
          { type: 'content_block_delta', index: 0, delta: { type: 'thinking_delta', thinking: 'Need a search.' } },
          { type: 'content_block_delta', index: 0, delta: { type: 'signature_delta', signature: 'sig-abc' } },
          { type: 'content_block_stop', index: 0 },
          { type: 'content_block_start', index: 1, content_block: { type: 'text', text: '' } },
          { type: 'content_block_delta', index: 1, delta: { type: 'text_delta', text: 'Searching.' } },
          { type: 'content_block_stop', index: 1 },
          {
            type: 'content_block_start',
            index: 2,
            content_block: { type: 'tool_use', id: 'toolu_1', name: 'web_search', input: {} },
          },
          {
            type: 'content_block_delta',
            index: 2,
            delta: { type: 'input_json_delta', partial_json: '{"query": "x"}' },
          },
          { type: 'content_block_stop', index: 2 },
          {
            type: 'message_delta',
            delta: { stop_reason: 'tool_use', stop_sequence: null },
            usage: { output_tokens: 40 },
          },
          { type: 'message_stop' },
        ] as unknown as RawMessageStreamEvent[]),
      ),
    );
    expect(events).toEqual([
      // Sent at message_start so that an interrupted stream keeps its exact input count.
      {
        type: 'usage',
        usage: {
          inputTokens: 25,
          cachedInputTokens: 0,
          cacheWriteInputTokens: 0,
          outputTokens: 1,
          reasoningTokens: 0,
          estimated: false,
        },
      },
      { type: 'reasoning', text: 'Need a search.' },
      { type: 'text', text: 'Searching.' },
      { type: 'tool_call_delta', index: 0, id: 'toolu_1', name: 'web_search' },
      { type: 'tool_call_delta', index: 0, argumentsDelta: '{"query": "x"}' },
      {
        type: 'usage',
        usage: {
          inputTokens: 25,
          cachedInputTokens: 0,
          cacheWriteInputTokens: 0,
          outputTokens: 40,
          reasoningTokens: 0,
          estimated: false,
        },
      },
      { type: 'finish', reason: 'tool_calls' },
      {
        type: 'continuation',
        state: { thinkingBlocks: [{ type: 'thinking', thinking: 'Need a search.', signature: 'sig-abc' }] },
      },
    ]);
  });

  it('maps refusal to content_filter', async () => {
    const events = await collect(
      translateAnthropicStream(
        fromArray([
          { type: 'message_start', message: { usage: { input_tokens: 1, output_tokens: 0 } } },
          {
            type: 'message_delta',
            delta: { stop_reason: 'refusal', stop_sequence: null },
            usage: { output_tokens: 0 },
          },
        ] as unknown as RawMessageStreamEvent[]),
      ),
    );
    expect(events.find((e) => e.type === 'finish')).toEqual({ type: 'finish', reason: 'content_filter' });
  });

  it('builds the request: system apart, thinking replayed first, tool results grouped in one user turn', () => {
    const messages: ChatMessage[] = [
      { role: 'system', content: 'Be brief.' },
      { role: 'system', content: 'Cite sources.' },
      { role: 'user', content: 'Q' },
      {
        role: 'assistant',
        content: '',
        toolCalls: [
          { id: 't1', name: 'a', arguments: '{"x":1}' },
          { id: 't2', name: 'b', arguments: '' },
        ],
        continuation: { thinkingBlocks: [{ type: 'thinking', thinking: 'hmm', signature: 's' }] },
      },
      { role: 'tool', toolCallId: 't1', name: 'a', content: 'r1' },
      { role: 'tool', toolCallId: 't2', name: 'b', content: 'r2' },
    ];
    expect(toAnthropicRequest(messages)).toEqual({
      system: 'Be brief.\n\nCite sources.',
      messages: [
        { role: 'user', content: 'Q' },
        {
          role: 'assistant',
          content: [
            { type: 'thinking', thinking: 'hmm', signature: 's' },
            { type: 'tool_use', id: 't1', name: 'a', input: { x: 1 } },
            { type: 'tool_use', id: 't2', name: 'b', input: {} },
          ],
        },
        {
          role: 'user',
          content: [
            { type: 'tool_result', tool_use_id: 't1', content: 'r1' },
            { type: 'tool_result', tool_use_id: 't2', content: 'r2' },
          ],
        },
      ],
    });
  });

  it('classifies errors by their body type, including mid-stream ones without a status', () => {
    const make = (type: string) =>
      new Anthropic.APIError(undefined, { type: 'error', error: { type } }, 'x', new Headers(), type as never);
    expect(classifyError('a', make('overloaded_error'), live, refineAnthropic).kind).toBe('overloaded');
    expect(classifyError('a', make('billing_error'), live, refineAnthropic).kind).toBe('quota_exhausted');
    expect(classifyError('a', make('authentication_error'), live, refineAnthropic).kind).toBe('auth');
    const http529 = new Anthropic.APIError(
      529,
      { type: 'error', error: { type: 'overloaded_error' } },
      'x',
      new Headers(),
      'overloaded_error',
    );
    expect(classifyError('a', http529, live, refineAnthropic).kind).toBe('overloaded');
  });
});

describe('Google adapter', () => {
  it('reports function calls as tool_calls (Gemini says STOP), leaves ids to the orchestrator, counts thoughts as output', async () => {
    const events = await collect(
      translateGoogleStream(
        fromArray([
          { candidates: [{ content: { role: 'model', parts: [{ text: 'Planning', thought: true }] } }] },
          {
            candidates: [
              {
                content: {
                  role: 'model',
                  parts: [{ functionCall: { name: 'web_search', args: { query: 'x' } }, thoughtSignature: 'ts1' }],
                },
                finishReason: 'STOP',
              },
            ],
            usageMetadata: { promptTokenCount: 9, candidatesTokenCount: 6, thoughtsTokenCount: 50 },
          },
        ] as never),
      ),
    );
    expect(events).toEqual([
      { type: 'reasoning', text: 'Planning' },
      {
        type: 'usage',
        usage: {
          inputTokens: 9,
          cachedInputTokens: 0,
          cacheWriteInputTokens: 0,
          outputTokens: 56,
          reasoningTokens: 50,
          estimated: false,
        },
      },
      { type: 'tool_call_delta', index: 0, name: 'web_search', argumentsDelta: '{"query":"x"}' },
      { type: 'finish', reason: 'tool_calls' },
      {
        type: 'continuation',
        state: {
          parts: [
            { text: 'Planning', thought: true },
            { functionCall: { name: 'web_search', args: { query: 'x' } }, thoughtSignature: 'ts1' },
          ],
        },
      },
    ]);
  });

  it('maps safety stops and blocked prompts to content_filter, MAX_TOKENS to length', async () => {
    const finish = async (chunks: unknown[]) =>
      (await collect(translateGoogleStream(fromArray(chunks as never)))).find((e) => e.type === 'finish');
    expect(await finish([{ candidates: [{ content: { parts: [] }, finishReason: 'SAFETY' }] }])).toEqual({
      type: 'finish',
      reason: 'content_filter',
    });
    expect(await finish([{ promptFeedback: { blockReason: 'SAFETY' } }])).toEqual({
      type: 'finish',
      reason: 'content_filter',
    });
    expect(
      await finish([{ candidates: [{ content: { parts: [{ text: 'a' }] }, finishReason: 'MAX_TOKENS' }] }]),
    ).toEqual({
      type: 'finish',
      reason: 'length',
    });
  });

  it('replays model parts verbatim (thought signatures) and never sends minted ids', () => {
    const replayed = toGoogleRequest([
      { role: 'user', content: 'Q' },
      {
        role: 'assistant',
        content: '',
        toolCalls: [{ id: 'local_0_0', name: 'web_search', arguments: '{"query":"x"}' }],
        continuation: {
          parts: [{ functionCall: { name: 'web_search', args: { query: 'x' } }, thoughtSignature: 'ts1' }],
        },
      },
      { role: 'tool', toolCallId: 'local_0_0', name: 'web_search', content: 'r' },
    ]);
    expect(replayed.contents[1]).toEqual({
      role: 'model',
      parts: [{ functionCall: { name: 'web_search', args: { query: 'x' } }, thoughtSignature: 'ts1' }],
    });
    expect(replayed.contents[2]).toEqual({
      role: 'user',
      parts: [{ functionResponse: { name: 'web_search', response: { output: 'r' } } }],
    });

    const rebuilt = toGoogleRequest([
      { role: 'system', content: 'S' },
      { role: 'assistant', content: 'Hi', toolCalls: [{ id: 'api-id-7', name: 't', arguments: '{}' }] },
    ]);
    expect(rebuilt).toEqual({
      systemInstruction: 'S',
      contents: [{ role: 'model', parts: [{ text: 'Hi' }, { functionCall: { id: 'api-id-7', name: 't', args: {} } }] }],
    });
  });
});

describe('error classification', () => {
  const fields = (status: number) => Object.assign(new Error('x'), { status });

  it('maps HTTP statuses to kinds', () => {
    const kind = (status: number) => classifyError('p', fields(status), live).kind;
    expect([401, 403, 402, 408, 429, 500, 502, 503, 529, 400, 404, 413].map(kind)).toEqual([
      'auth',
      'auth',
      'quota_exhausted',
      'timeout',
      'rate_limit',
      'server',
      'server',
      'overloaded',
      'overloaded',
      'invalid_request',
      'model_unavailable',
      'invalid_request',
    ]);
  });

  it('never reads status codes out of the message text', () => {
    expect(classifyError('p', new Error('max tokens is 512, got 503 more'), live).kind).toBe('unknown');
  });

  it('recognizes transport failures by their error code', () => {
    const reset = Object.assign(new TypeError('fetch failed'), { cause: { code: 'ECONNRESET' } });
    expect(classifyError('p', reset, live).kind).toBe('network');
    expect(classifyError('p', Object.assign(new Error('x'), { code: 'UND_ERR_SOCKET' }), live).kind).toBe('network');
    expect(classifyError('p', new DOMException('t', 'TimeoutError'), live).kind).toBe('timeout');
  });

  it('reports any failure as aborted once the request signal fired', () => {
    const controller = new AbortController();
    controller.abort();
    expect(classifyError('p', fields(503), controller.signal).kind).toBe('aborted');
  });

  it('wraps failures thrown mid-stream by an adapter', async () => {
    async function* failing() {
      yield 1;
      throw fields(503);
    }
    const stream = guardStream('p', live, () => failing());
    await expect(collect(stream)).rejects.toMatchObject({ name: 'ProviderError', kind: 'overloaded', provider: 'p' });
    const already = new ProviderError('p', 'auth', 'x');
    expect(classifyError('p', already, live)).toBe(already);
  });
});

describe('parseToolArguments', () => {
  it('accepts objects and empty input, rejects the rest', () => {
    expect(parseToolArguments('')).toEqual({});
    expect(parseToolArguments(' {"a":1} ')).toEqual({ a: 1 });
    expect(parseToolArguments('[1]')).toBeUndefined();
    expect(parseToolArguments('null')).toBeUndefined();
    expect(parseToolArguments('{"a":')).toBeUndefined();
  });
});

describe('configuration errors fail over instead of blaming the client', () => {
  it('classifies an Anthropic not_found_error (retired model) as model_unavailable', () => {
    const notFound = new Anthropic.APIError(
      404,
      { type: 'error', error: { type: 'not_found_error' } },
      'x',
      new Headers(),
      'not_found_error',
    );
    expect(classifyError('a', notFound, live, refineAnthropic).kind).toBe('model_unavailable');
  });

  describe('reads the structured Google error body to tell an invalid API key from a bad request', () => {
    const status = (reason: string) => ({
      error: {
        code: 400,
        message: 'API key not valid. Please pass a valid API key.',
        status: 'INVALID_ARGUMENT',
        details: [
          {
            '@type': 'type.googleapis.com/google.rpc.ErrorInfo',
            reason,
            domain: 'googleapis.com',
            metadata: { service: 'generativelanguage.googleapis.com' },
          },
        ],
      },
    });
    // Shape returned by the live streaming endpoint (smoke run): the google.rpc.Status is
    // serialized a second time, as the message of an outer error.
    const wrapped = (reason: string) =>
      JSON.stringify({ error: { message: JSON.stringify(status(reason), null, 2), code: 400, status: 'Bad Request' } });
    const flat = (reason: string) => JSON.stringify(status(reason));

    it.each([
      ['wrapped', wrapped],
      ['flat', flat],
    ])('%s google.rpc.Status', (_shape, body) => {
      const invalidKey = new ApiError({ message: body('API_KEY_INVALID'), status: 400 });
      expect(classifyError('g', invalidKey, live, refineGoogle).kind).toBe('auth');
      const badRequest = new ApiError({ message: body('SOMETHING_ELSE'), status: 400 });
      expect(classifyError('g', badRequest, live, refineGoogle).kind).toBe('invalid_request');
    });

    it('leaves a body that is not JSON as a bad request', () => {
      const notJson = new ApiError({ message: 'plain text', status: 400 });
      expect(classifyError('g', notJson, live, refineGoogle).kind).toBe('invalid_request');
      const innerNotJson = new ApiError({ message: JSON.stringify({ error: { message: 'plain' } }), status: 400 });
      expect(classifyError('g', innerNotJson, live, refineGoogle).kind).toBe('invalid_request');
    });
  });
});

describe('Anthropic credit exhaustion (the one documented text check)', () => {
  const error = (status: number | undefined, type: string, message: string) =>
    new Anthropic.APIError(status, { type: 'error', error: { type, message } }, message, new Headers(), type as never);

  it('fails over when the credit balance is too low', () => {
    const low = error(400, 'invalid_request_error', 'Your credit balance is too low to access the API.');
    expect(classifyError('a', low, live, refineAnthropic).kind).toBe('quota_exhausted');
  });

  it('keeps every other invalid request as invalid_request', () => {
    expect(
      classifyError('a', error(400, 'invalid_request_error', 'prompt is too long'), live, refineAnthropic).kind,
    ).toBe('invalid_request');
    // Same words, but not the narrow case: another status or another type is not reinterpreted.
    expect(classifyError('a', error(422, 'invalid_request_error', 'credit balance'), live, refineAnthropic).kind).toBe(
      'invalid_request',
    );
    expect(classifyError('a', error(400, 'api_error', 'credit balance'), live, refineAnthropic).kind).toBe('server');
  });
});

describe('cached input tokens, per provider convention', () => {
  it('OpenAI: cached_tokens is a subset of prompt_tokens', async () => {
    const events = await collect(
      translateOpenAIStream(
        fromArray([
          chunk({ delta: { content: 'ok' }, finish_reason: 'stop' }),
          chunk(null, {
            usage: {
              prompt_tokens: 1000,
              completion_tokens: 5,
              total_tokens: 1005,
              prompt_tokens_details: { cached_tokens: 768 },
            },
          }),
        ]),
      ),
    );
    expect(events.at(-1)).toMatchObject({ type: 'usage', usage: { inputTokens: 1000, cachedInputTokens: 768 } });
  });

  it('DeepSeek: prompt_cache_hit_tokens, outside the OpenAI schema', async () => {
    const usage = {
      prompt_tokens: 1000,
      completion_tokens: 5,
      total_tokens: 1005,
      prompt_cache_hit_tokens: 900,
      prompt_cache_miss_tokens: 100,
    };
    const events = await collect(
      translateOpenAIStream(fromArray([chunk({ delta: {}, finish_reason: 'stop' }), chunk(null, { usage } as never)])),
    );
    expect(events.at(-1)).toMatchObject({ type: 'usage', usage: { inputTokens: 1000, cachedInputTokens: 900 } });
  });

  it('Anthropic: cache reads and writes are reported apart and added to the input total', async () => {
    const events = await collect(
      translateAnthropicStream(
        fromArray([
          {
            type: 'message_start',
            message: {
              usage: {
                input_tokens: 50,
                cache_read_input_tokens: 900,
                cache_creation_input_tokens: 100,
                output_tokens: 1,
              },
            },
          },
          {
            type: 'message_delta',
            delta: { stop_reason: 'end_turn', stop_sequence: null },
            usage: { output_tokens: 7 },
          },
        ] as unknown as RawMessageStreamEvent[]),
      ),
    );
    expect(events.filter((e) => e.type === 'usage').at(-1)).toEqual({
      type: 'usage',
      usage: {
        inputTokens: 1050,
        cachedInputTokens: 900,
        cacheWriteInputTokens: 100,
        outputTokens: 7,
        reasoningTokens: 0,
        estimated: false,
      },
    });
  });

  it('Google: cachedContentTokenCount is a subset of promptTokenCount', async () => {
    const events = await collect(
      translateGoogleStream(
        fromArray([
          {
            candidates: [{ content: { parts: [{ text: 'ok' }] }, finishReason: 'STOP' }],
            usageMetadata: { promptTokenCount: 2000, cachedContentTokenCount: 1500, candidatesTokenCount: 3 },
          },
        ] as never),
      ),
    );
    expect(events.find((e) => e.type === 'usage')).toMatchObject({
      usage: { inputTokens: 2000, cachedInputTokens: 1500 },
    });
  });
});

describe('cache writes, per provider convention', () => {
  it('OpenAI: cache_write_tokens, a subset of prompt_tokens apart from cached_tokens', async () => {
    const usage = {
      prompt_tokens: 1000,
      completion_tokens: 5,
      total_tokens: 1005,
      prompt_tokens_details: { cached_tokens: 600, cache_write_tokens: 300 },
    };
    const events = await collect(
      translateOpenAIStream(fromArray([chunk({ delta: {}, finish_reason: 'stop' }), chunk(null, { usage })])),
    );
    expect(events.at(-1)).toMatchObject({
      type: 'usage',
      usage: { inputTokens: 1000, cachedInputTokens: 600, cacheWriteInputTokens: 300 },
    });
  });
});
