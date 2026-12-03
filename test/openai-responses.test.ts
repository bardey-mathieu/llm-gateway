import OpenAI from 'openai';
import type { ResponseStreamEvent } from 'openai/resources/responses/responses';
import { describe, expect, it } from 'vitest';
import type { ChatMessage } from '../src/domain/messages.js';
import { classifyError, guardStream } from '../src/providers/classify.js';
import {
  refineOpenAIResponses,
  toResponsesInput,
  toResponsesTools,
  translateResponsesStream,
} from '../src/providers/openai-responses.js';
import { collect, fromArray } from './helpers.js';

const live = new AbortController().signal;
const ev = (event: Record<string, unknown>) => ({ sequence_number: 0, ...event }) as unknown as ResponseStreamEvent;

const usage = {
  input_tokens: 100,
  input_tokens_details: { cached_tokens: 60, cache_write_tokens: 30 },
  output_tokens: 50,
  output_tokens_details: { reasoning_tokens: 40 },
  total_tokens: 150,
};
const reasoningItem = { type: 'reasoning', id: 'rs_1', summary: [], encrypted_content: 'ENC-1', status: 'completed' };
const callItem = {
  type: 'function_call',
  id: 'fc_1',
  call_id: 'call_1',
  name: 'web_search',
  arguments: '{"query":"tides"}',
  status: 'completed',
};
const response = (status: string, extra: Record<string, unknown> = {}) => ({ id: 'resp_1', status, usage, ...extra });

describe('OpenAI Responses stream translation', () => {
  it('translates reasoning, a streamed function call and usage, and keeps the output items for replay', async () => {
    const events = await collect(
      translateResponsesStream(
        fromArray([
          ev({ type: 'response.created', response: response('in_progress') }),
          ev({
            type: 'response.output_item.added',
            output_index: 0,
            item: { ...reasoningItem, encrypted_content: 'PARTIAL' },
          }),
          ev({ type: 'response.reasoning_summary_text.delta', output_index: 0, summary_index: 0, delta: 'Search.' }),
          ev({ type: 'response.output_item.done', output_index: 0, item: reasoningItem }),
          ev({ type: 'response.output_item.added', output_index: 1, item: { ...callItem, arguments: '' } }),
          ev({ type: 'response.function_call_arguments.delta', output_index: 1, delta: '{"query":' }),
          ev({ type: 'response.function_call_arguments.delta', output_index: 1, delta: '"tides"}' }),
          ev({ type: 'response.output_item.done', output_index: 1, item: callItem }),
          ev({ type: 'response.completed', response: response('completed') }),
        ]),
      ),
    );
    expect(events).toEqual([
      { type: 'reasoning', text: 'Search.' },
      { type: 'tool_call_delta', index: 1, id: 'call_1', name: 'web_search' },
      { type: 'tool_call_delta', index: 1, argumentsDelta: '{"query":' },
      { type: 'tool_call_delta', index: 1, argumentsDelta: '"tides"}' },
      {
        type: 'usage',
        usage: {
          inputTokens: 100,
          cachedInputTokens: 60,
          cacheWriteInputTokens: 30,
          outputTokens: 50,
          reasoningTokens: 40,
          estimated: false,
        },
      },
      // The `done` reasoning item, not the partial one from `added`.
      { type: 'continuation', state: { items: [reasoningItem, callItem] } },
      { type: 'finish', reason: 'tool_calls' },
    ]);
  });

  it('separates the parts of a reasoning summary', async () => {
    const summary = (summary_index: number, delta: string) =>
      ev({ type: 'response.reasoning_summary_text.delta', output_index: 0, summary_index, delta });
    const events = await collect(
      translateResponsesStream(fromArray([summary(0, '**Plan**'), summary(0, ' search'), summary(1, '**Check**')])),
    );
    expect(events.map((e) => (e.type === 'reasoning' ? e.text : '')).join('')).toBe('**Plan** search\n\n**Check**');
  });

  it('streams text, and takes function arguments that come whole, without deltas', async () => {
    const message = { type: 'message', id: 'msg_1', role: 'assistant', status: 'completed', content: [] };
    const events = await collect(
      translateResponsesStream(
        fromArray([
          ev({ type: 'response.output_text.delta', output_index: 0, content_index: 0, delta: 'Hi' }),
          ev({ type: 'response.output_item.done', output_index: 0, item: message }),
          ev({ type: 'response.output_item.added', output_index: 1, item: { ...callItem, arguments: '' } }),
          ev({ type: 'response.output_item.done', output_index: 1, item: callItem }),
          ev({ type: 'response.completed', response: response('completed') }),
        ]),
      ),
    );
    expect(events.filter((e) => e.type === 'text' || e.type === 'tool_call_delta')).toEqual([
      { type: 'text', text: 'Hi' },
      { type: 'tool_call_delta', index: 1, id: 'call_1', name: 'web_search' },
      { type: 'tool_call_delta', index: 1, argumentsDelta: '{"query":"tides"}' },
    ]);
  });

  it.each([
    ['max_output_tokens', 'length'],
    ['content_filter', 'content_filter'],
  ])('maps an incomplete response (%s) to %s, with its usage', async (reason, finish) => {
    const incomplete = response('incomplete', { incomplete_details: { reason } });
    const events = await collect(
      translateResponsesStream(fromArray([ev({ type: 'response.incomplete', response: incomplete })])),
    );
    expect(events[0]).toMatchObject({ type: 'usage' });
    expect(events.at(-1)).toEqual({ type: 'finish', reason: finish });
  });

  it('yields no finish when the stream ends before the response does', async () => {
    const events = await collect(
      translateResponsesStream(fromArray([ev({ type: 'response.output_text.delta', output_index: 0, delta: 'Hi' })])),
    );
    // The orchestrator turns a missing finish into a network failure.
    expect(events).toEqual([{ type: 'text', text: 'Hi' }]);
  });

  it('reports the usage of a failed response, then fails with its classified error', async () => {
    const failed = ev({
      type: 'response.failed',
      response: response('failed', { error: { code: 'server_error', message: 'The model crashed.' } }),
    });
    const seen: string[] = [];
    const consume = async () => {
      const stream = guardStream('o', live, () => translateResponsesStream(fromArray([failed])), refineOpenAIResponses);
      for await (const event of stream) seen.push(event.type);
    };
    // No HTTP response, so no request id header: the response id is kept in the message.
    await expect(consume()).rejects.toMatchObject({
      kind: 'server',
      provider: 'o',
      message: expect.stringContaining('resp_1'),
    });
    expect(seen).toEqual(['usage']);
  });
});

describe('OpenAI Responses errors', () => {
  it('keeps a transport failure that carries a string code out of the stream-code mapping', () => {
    const kind = (code: string) =>
      classifyError('o', Object.assign(new Error('socket hang up'), { code }), live, refineOpenAIResponses).kind;
    // Retried and failed over as a network error, not rejected as an invalid request.
    expect(kind('ECONNRESET')).toBe('network');
    expect(kind('server_error')).toBe('unknown');
  });

  it('classifies errors sent in the stream, which have no HTTP status, by their code', () => {
    const streamed = (code: string) => new OpenAI.APIError(undefined, { code, message: 'm' }, 'm', undefined);
    const kind = (error: unknown) => classifyError('o', error, live, refineOpenAIResponses).kind;
    expect(kind(streamed('rate_limit_exceeded'))).toBe('rate_limit');
    expect(kind(streamed('server_error'))).toBe('server');
    expect(kind(streamed('insufficient_quota'))).toBe('quota_exhausted');
    expect(kind(streamed('context_length_exceeded'))).toBe('invalid_request');
    // With an HTTP status, the status decides, as for every provider.
    expect(kind(new OpenAI.APIError(401, { code: 'invalid_api_key', message: 'm' }, 'm', new Headers()))).toBe('auth');
  });
});

describe('OpenAI Responses request', () => {
  const history: ChatMessage[] = [
    { role: 'system', content: 'Be brief.' },
    { role: 'user', content: 'Tides?' },
    {
      role: 'assistant',
      content: '',
      toolCalls: [{ id: 'call_1', name: 'web_search', arguments: '{"query":"tides"}' }],
      continuation: { items: [reasoningItem, callItem] },
    },
    { role: 'tool', toolCallId: 'call_1', name: 'web_search', content: '[1] Tides' },
  ];

  it('replays a turn verbatim from its continuation', () => {
    expect(toResponsesInput(history)).toEqual([
      { role: 'system', content: 'Be brief.' },
      { role: 'user', content: 'Tides?' },
      reasoningItem,
      callItem,
      { type: 'function_call_output', call_id: 'call_1', output: '[1] Tides' },
    ]);
  });

  it('rebuilds a turn without continuation, function calls without item id', () => {
    const turn: ChatMessage = {
      role: 'assistant',
      content: 'Let me check.',
      toolCalls: [{ id: 'call_1', name: 'web_search', arguments: '{"query":"tides"}' }],
    };
    // An item id on the function call would require its reasoning item next to it.
    expect(toResponsesInput([turn])).toEqual([
      { role: 'assistant', content: 'Let me check.' },
      { type: 'function_call', call_id: 'call_1', name: 'web_search', arguments: '{"query":"tides"}' },
    ]);
  });

  it('declares tools as non-strict functions', () => {
    const spec = { name: 't', description: 'd', parameters: { type: 'object' } };
    expect(toResponsesTools([spec])).toEqual([
      { type: 'function', name: 't', description: 'd', parameters: { type: 'object' }, strict: false },
    ]);
  });
});
