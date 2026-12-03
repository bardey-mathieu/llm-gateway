import type { AddressInfo } from 'node:net';
import type { FastifyInstance } from 'fastify';
import { afterEach, describe, expect, it } from 'vitest';
import { systemClock } from '../src/clock.js';
import type { GatewayEvent } from '../src/domain/events.js';
import { buildApp } from '../src/http/app.js';
import { ApiKeyAuth, sha256 } from '../src/http/auth.js';
import { CancelRegistry, InMemoryCancelBus } from '../src/http/cancel.js';
import { SlidingWindowRateLimiter } from '../src/http/rate-limit.js';
import { shutdown } from '../src/http/shutdown.js';
import { createAdapters } from '../src/providers/factory.js';
import { catalogSchema } from '../src/registry/catalog.js';
import { ModelRegistry } from '../src/registry/registry.js';
import { ToolRegistry } from '../src/tools/registry.js';
import { createWebSearchTool, fakeSearchBackend } from '../src/tools/web-search.js';
import type { UsageRecord } from '../src/usage/sink.js';
import {
  type Upstream,
  anthropicMessageStart,
  anthropicStream,
  geminiStream,
  jsonError,
  openAIStream,
  responsesStream,
  startUpstream,
} from './support/fake-upstream.js';

const KEY = 'integration-key';
const cleanups: Array<() => Promise<unknown>> = [];
afterEach(async () => {
  await Promise.all(cleanups.splice(0).map((cleanup) => cleanup()));
});

interface Upstreams {
  openai?: Upstream;
  responses?: Upstream;
  anthropic?: Upstream;
  google?: Upstream;
}

// Cache reads are free and cache writes cost double here, so a test sees at once whether both were read.
const pricing = {
  inputMicroUsdPerMTok: 1_000_000,
  cachedInputMicroUsdPerMTok: 0,
  cacheWriteMicroUsdPerMTok: 2_000_000,
  outputMicroUsdPerMTok: 1_000_000,
};

/** Real server on an ephemeral port, real SDK adapters pointed at the fake upstreams. */
async function startGateway(upstreams: Upstreams) {
  for (const upstream of Object.values(upstreams)) cleanups.push(() => upstream.close());
  const unused = 'http://127.0.0.1:9';
  const catalog = catalogSchema.parse({
    providers: {
      openai: { kind: 'openai-compatible', baseUrl: `${upstreams.openai?.url ?? unused}/v1`, apiKeyEnv: 'OPENAI_KEY' },
      responses: {
        kind: 'openai-responses',
        baseUrl: `${upstreams.responses?.url ?? unused}/v1`,
        apiKeyEnv: 'OPENAI_KEY',
      },
      anthropic: { kind: 'anthropic', baseUrl: upstreams.anthropic?.url ?? unused, apiKeyEnv: 'ANTHROPIC_KEY' },
      google: { kind: 'google', baseUrl: upstreams.google?.url ?? unused, apiKeyEnv: 'GOOGLE_KEY' },
    },
    models: {
      oa: { provider: 'openai', providerModel: 'oa-up', pricing, maxOutputTokens: 256, fallbacks: ['an'] },
      rs: { provider: 'responses', providerModel: 'rs-up', pricing, maxOutputTokens: 256 },
      an: { provider: 'anthropic', providerModel: 'an-up', pricing, maxOutputTokens: 256 },
      go: { provider: 'google', providerModel: 'go-up', pricing, maxOutputTokens: 256 },
    },
  });
  const secrets: Record<string, string> = { OPENAI_KEY: 'sk-oa', ANTHROPIC_KEY: 'sk-an', GOOGLE_KEY: 'g-key' };
  const bus = new InMemoryCancelBus();
  const cancelRegistry = new CancelRegistry(bus);
  const usage: UsageRecord[] = [];
  const app: FastifyInstance = buildApp({
    registry: new ModelRegistry(catalog, systemClock),
    run: {
      adapters: createAdapters(catalog.providers, (name) => secrets[name]),
      tools: new ToolRegistry([createWebSearchTool(fakeSearchBackend)]),
      clock: systemClock,
      policy: {
        maxToolTurns: 3,
        maxAttemptsPerModel: 2,
        backoffBaseMs: 10,
        backoffMaxMs: 50,
        firstEventTimeoutMs: 5_000,
        toolTimeoutMs: 2_000,
      },
    },
    auth: new ApiKeyAuth([{ id: 'team-int', sha256: sha256(KEY).toString('hex') }]),
    rateLimiter: new SlidingWindowRateLimiter(1000, 60_000, systemClock),
    cancelBus: bus,
    cancelRegistry,
    usageSink: { record: (record) => usage.push(record) },
    clock: systemClock,
    requestTimeoutMs: 10_000,
    sseHeartbeatMs: 60_000,
  });
  await app.listen({ port: 0, host: '127.0.0.1' });
  cleanups.push(() => app.close());
  const { port } = app.server.address() as AddressInfo;
  return { base: `http://127.0.0.1:${port}`, usage, app, cancelRegistry };
}

function post(base: string, path: string, body: object | undefined, signal?: AbortSignal) {
  return fetch(`${base}${path}`, {
    method: 'POST',
    headers: { authorization: `Bearer ${KEY}`, ...(body && { 'content-type': 'application/json' }) },
    ...(body && { body: JSON.stringify(body) }),
    ...(signal && { signal }),
  });
}

const readers = new WeakMap<Response, { reader: ReadableStreamDefaultReader<Uint8Array>; buffer: string }>();

/**
 * Reads SSE events until `stop` returns true or the stream ends. Can be called again on the same
 * response to continue where the previous call stopped.
 */
async function readEvents(response: Response, stop: (event: GatewayEvent) => boolean = () => false) {
  let state = readers.get(response);
  if (!state) {
    const reader = response.body?.getReader();
    if (!reader) throw new Error('no body');
    state = { reader, buffer: '' };
    readers.set(response, state);
  }
  const decoder = new TextDecoder();
  const events: GatewayEvent[] = [];
  for (;;) {
    let end: number;
    while ((end = state.buffer.indexOf('\n\n')) !== -1) {
      const frame = state.buffer.slice(0, end);
      state.buffer = state.buffer.slice(end + 2);
      const data = frame.split('\n').find((line) => line.startsWith('data: '));
      if (!data) continue;
      const event = JSON.parse(data.slice(6)) as GatewayEvent;
      events.push(event);
      if (stop(event)) return events;
    }
    const { done, value } = await state.reader.read();
    if (done) return events;
    state.buffer += decoder.decode(value, { stream: true });
  }
}

async function eventually(check: () => boolean, timeoutMs = 2000) {
  const start = Date.now();
  while (!check()) {
    if (Date.now() - start > timeoutMs) throw new Error('condition not met in time');
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
}

const ask = (model: string, content = 'search: tides') => ({ model, messages: [{ role: 'user', content }] });
const textOf = (events: GatewayEvent[]) => events.map((e) => (e.type === 'text_delta' ? e.text : '')).join('');

describe('OpenAI-compatible provider through the real SDK', () => {
  it('runs a tool round and reads the usage chunk sent after finish_reason', async () => {
    const openai = await startUpstream((_request, res, index) => {
      if (index === 0) {
        openAIStream(res, [
          {
            choices: [
              {
                index: 0,
                delta: {
                  role: 'assistant',
                  tool_calls: [
                    { index: 0, id: 'call_1', type: 'function', function: { name: 'web_search', arguments: '' } },
                  ],
                },
                finish_reason: null,
              },
            ],
          },
          {
            choices: [
              {
                index: 0,
                delta: { tool_calls: [{ index: 0, function: { arguments: '{"query":"tides"}' } }] },
                finish_reason: null,
              },
            ],
          },
          { choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] },
          { choices: [], usage: { prompt_tokens: 20, completion_tokens: 10, total_tokens: 30 } },
        ]);
      } else {
        openAIStream(res, [
          { choices: [{ index: 0, delta: { content: 'The Moon [1].' }, finish_reason: null }] },
          { choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] },
          // Second call of the tool loop: most of the resent history is a cache hit.
          {
            choices: [],
            usage: {
              prompt_tokens: 60,
              completion_tokens: 5,
              total_tokens: 65,
              prompt_tokens_details: { cached_tokens: 50, cache_write_tokens: 5 },
            },
          },
        ]);
      }
    });
    const { base, usage } = await startGateway({ openai });
    const events = await readEvents(await post(base, '/v1/chat', ask('oa')));

    expect(events.map((e) => e.type)).toEqual(['meta', 'tool_started', 'tool_finished', 'text_delta', 'usage', 'done']);
    expect(textOf(events)).toBe('The Moon [1].');
    expect(events.find((e) => e.type === 'usage')).toMatchObject({
      usage: { inputTokens: 80, cachedInputTokens: 50, cacheWriteInputTokens: 5, outputTokens: 15, estimated: false },
      // Call 1: 20 input + 10 output. Call 2: (60 - 50 - 5) input + 5 written × 2 + 5 output.
      costMicroUsd: 50,
    });

    expect(openai.requests).toHaveLength(2);
    const first = openai.requests[0];
    expect(first?.path).toBe('/v1/chat/completions');
    expect(first?.headers.authorization).toBe('Bearer sk-oa');
    expect(first?.body).toMatchObject({
      model: 'oa-up',
      stream: true,
      stream_options: { include_usage: true },
      max_completion_tokens: 256,
    });
    const second = openai.requests[1]?.body.messages as Array<Record<string, unknown>>;
    expect(second.at(-2)).toMatchObject({ role: 'assistant', tool_calls: [{ id: 'call_1' }] });
    expect(second.at(-1)).toMatchObject({ role: 'tool', tool_call_id: 'call_1' });
    expect(usage[0]).toMatchObject({ status: 'completed', model: 'oa' });
  });

  it('retries in the gateway only (SDK retries off), then fails over to the next provider', async () => {
    const openai = await startUpstream((_request, res) =>
      jsonError(res, 503, { error: { message: 'engine overloaded, org org-secret', type: 'server_error' } }),
    );
    const anthropic = await startUpstream((_request, res) =>
      anthropicStream(res, [
        anthropicMessageStart(12),
        { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
        { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'Backup answer' } },
        { type: 'content_block_stop', index: 0 },
        { type: 'message_delta', delta: { stop_reason: 'end_turn', stop_sequence: null }, usage: { output_tokens: 3 } },
        { type: 'message_stop' },
      ]),
    );
    const { base, usage } = await startGateway({ openai, anthropic });
    const response = await post(base, '/v1/chat', ask('oa', 'hello'));
    const events = await readEvents(response);

    expect(openai.requests).toHaveLength(2); // MAX_ATTEMPTS_PER_MODEL, not 2 × (1 + SDK retries)
    expect(events[1]).toEqual({ type: 'fallback', from: 'oa', to: 'an', reason: 'overloaded' });
    expect(textOf(events)).toBe('Backup answer');
    expect(JSON.stringify(events)).not.toContain('org-secret');
    // Anthropic SDK 1.x sends the API key as a bearer token.
    expect(anthropic.requests[0]?.headers.authorization).toBe('Bearer sk-an');
    expect(usage[0]).toMatchObject({
      model: 'an',
      usage: { inputTokens: 12, cachedInputTokens: 0, cacheWriteInputTokens: 0, outputTokens: 3 },
    });
  });

  it('aborts the upstream call when the client disconnects, and still records usage', async () => {
    const openai = await startUpstream((_request, res) =>
      openAIStream(res, [{ choices: [{ index: 0, delta: { content: 'Once upon a time' }, finish_reason: null }] }], {
        hang: true,
      }),
    );
    const { base, usage } = await startGateway({ openai });
    const client = new AbortController();
    const response = await post(base, '/v1/chat', ask('oa', 'story'), client.signal);
    await readEvents(response, (event) => event.type === 'text_delta');
    client.abort();

    await openai.clientAborted; // the gateway closed its upstream connection
    await eventually(() => usage.length === 1);
    expect(usage[0]).toMatchObject({ status: 'cancelled', usage: { estimated: true, outputTokens: 4 } });
  });

  it('cancels a running stream through the cancel endpoint', async () => {
    const openai = await startUpstream((_request, res) =>
      openAIStream(res, [{ choices: [{ index: 0, delta: { content: 'Thinking' }, finish_reason: null }] }], {
        hang: true,
      }),
    );
    const { base, usage } = await startGateway({ openai });
    const response = await post(base, '/v1/chat', ask('oa', 'long task'));
    const head = await readEvents(response, (event) => event.type === 'text_delta');
    const meta = head[0];
    if (meta?.type !== 'meta') throw new Error('expected meta first');

    const cancel = await post(base, `/v1/requests/${meta.requestId}/cancel`, undefined);
    expect(cancel.status).toBe(202);
    const rest = await readEvents(response);
    expect(rest.at(-1)).toMatchObject({ type: 'error', code: 'cancelled' });
    await openai.clientAborted;
    expect(usage[0]?.status).toBe('cancelled');
  });
});

describe('OpenAI Responses provider through the real SDK', () => {
  const reasoning = { type: 'reasoning', id: 'rs_1', summary: [], encrypted_content: 'ENC-1', status: 'completed' };
  const call = {
    type: 'function_call',
    id: 'fc_1',
    call_id: 'call_1',
    name: 'web_search',
    arguments: '{"query":"tides"}',
    status: 'completed',
  };
  const usage = (input: number, cached: number, output: number) => ({
    input_tokens: input,
    input_tokens_details: { cached_tokens: cached, cache_write_tokens: 0 },
    output_tokens: output,
    output_tokens_details: { reasoning_tokens: 0 },
    total_tokens: input + output,
  });

  it('replays the encrypted reasoning on the tool round, statelessly', async () => {
    const responses = await startUpstream((_request, res, index) => {
      if (index === 0) {
        responsesStream(res, [
          { type: 'response.created', response: { status: 'in_progress' } },
          { type: 'response.output_item.added', output_index: 0, item: { ...reasoning, encrypted_content: null } },
          { type: 'response.output_item.done', output_index: 0, item: reasoning },
          { type: 'response.output_item.added', output_index: 1, item: { ...call, arguments: '' } },
          {
            type: 'response.function_call_arguments.delta',
            output_index: 1,
            item_id: 'fc_1',
            delta: '{"query":"tides"}',
          },
          { type: 'response.output_item.done', output_index: 1, item: call },
          { type: 'response.completed', response: { status: 'completed', usage: usage(20, 0, 10) } },
        ]);
      } else {
        responsesStream(res, [
          {
            type: 'response.output_text.delta',
            output_index: 0,
            content_index: 0,
            item_id: 'msg_1',
            delta: 'High tide [1].',
          },
          { type: 'response.completed', response: { status: 'completed', usage: usage(60, 50, 5) } },
        ]);
      }
    });
    const { base, usage: records } = await startGateway({ responses });
    const events = await readEvents(await post(base, '/v1/chat', ask('rs')));

    expect(events.map((e) => e.type)).toEqual(['meta', 'tool_started', 'tool_finished', 'text_delta', 'usage', 'done']);
    expect(textOf(events)).toBe('High tide [1].');
    expect(events.find((e) => e.type === 'usage')).toMatchObject({
      usage: { inputTokens: 80, cachedInputTokens: 50, outputTokens: 15, estimated: false },
      // Call 1: 20 input + 10 output. Call 2: (60 - 50) input, 50 cache reads free, 5 output.
      costMicroUsd: 45,
    });

    expect(responses.requests).toHaveLength(2);
    const first = responses.requests[0];
    expect(first?.path).toBe('/v1/responses');
    expect(first?.headers.authorization).toBe('Bearer sk-oa');
    expect(first?.body).toMatchObject({
      model: 'rs-up',
      stream: true,
      store: false,
      include: ['reasoning.encrypted_content'],
      max_output_tokens: 256,
      tools: [{ type: 'function', name: 'web_search', strict: false }],
    });
    // The second call carries the first call's output items verbatim, then the tool result.
    expect((responses.requests[1]?.body.input as unknown[]).slice(-3)).toEqual([
      reasoning,
      call,
      { type: 'function_call_output', call_id: 'call_1', output: expect.stringContaining('[1]') },
    ]);
    expect(records[0]).toMatchObject({ status: 'completed', model: 'rs' });
  });

  it('retries a rate limit sent as a stream error event, before any output', async () => {
    const responses = await startUpstream((_request, res, index) => {
      if (index === 0) {
        responsesStream(res, [
          { type: 'response.created', response: { status: 'in_progress' } },
          { type: 'error', code: 'rate_limit_exceeded', message: 'Slow down.', param: null },
        ]);
      } else {
        responsesStream(res, [
          { type: 'response.output_text.delta', output_index: 0, content_index: 0, item_id: 'msg_1', delta: 'Hello' },
          { type: 'response.completed', response: { status: 'completed', usage: usage(5, 0, 1) } },
        ]);
      }
    });
    const { base } = await startGateway({ responses });
    const events = await readEvents(await post(base, '/v1/chat', ask('rs', 'hello')));

    expect(responses.requests).toHaveLength(2);
    expect(events.some((e) => e.type === 'fallback')).toBe(false);
    expect(textOf(events)).toBe('Hello');
  });
});

describe('Anthropic provider through the real SDK', () => {
  it('replays thinking blocks with their signature on the tool round', async () => {
    const anthropic = await startUpstream((_request, res, index) => {
      if (index === 0) {
        anthropicStream(res, [
          anthropicMessageStart(30),
          { type: 'content_block_start', index: 0, content_block: { type: 'thinking', thinking: '', signature: '' } },
          { type: 'content_block_delta', index: 0, delta: { type: 'thinking_delta', thinking: 'Search first.' } },
          { type: 'content_block_delta', index: 0, delta: { type: 'signature_delta', signature: 'SIG-1' } },
          { type: 'content_block_stop', index: 0 },
          {
            type: 'content_block_start',
            index: 1,
            content_block: { type: 'tool_use', id: 'toolu_9', name: 'web_search', input: {} },
          },
          { type: 'content_block_delta', index: 1, delta: { type: 'input_json_delta', partial_json: '{"query":' } },
          { type: 'content_block_delta', index: 1, delta: { type: 'input_json_delta', partial_json: '"tides"}' } },
          { type: 'content_block_stop', index: 1 },
          {
            type: 'message_delta',
            delta: { stop_reason: 'tool_use', stop_sequence: null },
            usage: { output_tokens: 25 },
          },
          { type: 'message_stop' },
        ]);
      } else {
        anthropicStream(res, [
          anthropicMessageStart(90),
          { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
          { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'Answer [1].' } },
          { type: 'content_block_stop', index: 0 },
          {
            type: 'message_delta',
            delta: { stop_reason: 'end_turn', stop_sequence: null },
            usage: { output_tokens: 4 },
          },
          { type: 'message_stop' },
        ]);
      }
    });
    const { base } = await startGateway({ anthropic });
    const events = await readEvents(await post(base, '/v1/chat', ask('an')));

    expect(events.map((e) => e.type)).toEqual([
      'meta',
      'reasoning_delta',
      'tool_started',
      'tool_finished',
      'text_delta',
      'usage',
      'done',
    ]);
    const messages = anthropic.requests[1]?.body.messages as Array<{ role: string; content: unknown }>;
    expect(messages[1]).toEqual({
      role: 'assistant',
      content: [
        { type: 'thinking', thinking: 'Search first.', signature: 'SIG-1' },
        { type: 'tool_use', id: 'toolu_9', name: 'web_search', input: { query: 'tides' } },
      ],
    });
    expect(messages[2]?.content).toEqual([expect.objectContaining({ type: 'tool_result', tool_use_id: 'toolu_9' })]);
  });

  it('ends the stream on a mid-stream error after text, without failing over', async () => {
    const anthropic = await startUpstream((_request, res) =>
      anthropicStream(res, [
        anthropicMessageStart(5),
        { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
        { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'Half an ans' } },
        { type: 'error', error: { type: 'overloaded_error', message: 'Overloaded on cluster c-77' } },
      ]),
    );
    const { base, usage } = await startGateway({ anthropic });
    const events = await readEvents(await post(base, '/v1/chat', ask('an', 'hi')));
    expect(events.map((e) => e.type)).toEqual(['meta', 'text_delta', 'usage', 'error']);
    expect(events.at(-1)).toMatchObject({ code: 'upstream_unavailable' });
    expect(JSON.stringify(events)).not.toContain('c-77');
    expect(anthropic.requests).toHaveLength(1);
    expect(usage[0]).toMatchObject({ status: 'failed', usage: { estimated: true } });
  });
});

describe('Google provider through the real SDK', () => {
  it('sends the thought signature back with the function call on the tool round', async () => {
    const google = await startUpstream((_request, res, index) => {
      if (index === 0) {
        geminiStream(res, [
          {
            candidates: [
              {
                content: {
                  role: 'model',
                  parts: [
                    {
                      functionCall: { name: 'web_search', args: { query: 'tides' } },
                      thoughtSignature: 'VGhvdWdodA==',
                    },
                  ],
                },
                finishReason: 'STOP',
                index: 0,
              },
            ],
            usageMetadata: {
              promptTokenCount: 15,
              candidatesTokenCount: 5,
              thoughtsTokenCount: 40,
              totalTokenCount: 60,
            },
          },
        ]);
      } else {
        geminiStream(res, [
          {
            candidates: [
              { content: { role: 'model', parts: [{ text: 'Tidal answer [1].' }] }, finishReason: 'STOP', index: 0 },
            ],
            usageMetadata: { promptTokenCount: 70, candidatesTokenCount: 6, totalTokenCount: 76 },
          },
        ]);
      }
    });
    const { base } = await startGateway({ google });
    const events = await readEvents(await post(base, '/v1/chat', ask('go')));

    expect(textOf(events)).toBe('Tidal answer [1].');
    expect(events.find((e) => e.type === 'usage')).toMatchObject({
      usage: { inputTokens: 85, cachedInputTokens: 0, cacheWriteInputTokens: 0, outputTokens: 51, reasoningTokens: 40 },
    });
    const first = google.requests[0];
    expect(first?.path).toContain('/models/go-up:streamGenerateContent');
    expect(first?.path).toContain('alt=sse');
    expect(first?.headers['x-goog-api-key']).toBe('g-key');
    const contents = google.requests[1]?.body.contents as Array<{
      role: string;
      parts: Array<Record<string, unknown>>;
    }>;
    expect(contents[1]).toEqual({
      role: 'model',
      parts: [{ functionCall: { name: 'web_search', args: { query: 'tides' } }, thoughtSignature: 'VGhvdWdodA==' }],
    });
    expect(contents[2]?.parts[0]).toMatchObject({ functionResponse: { name: 'web_search' } });
    expect(contents[2]?.parts[0]?.functionResponse).not.toHaveProperty('id');
  });
});

describe('interrupted requests: every provider records a realistic usage', () => {
  const story = 'word '.repeat(400); // 2000 characters, about 500 tokens

  it('Anthropic: a disconnect mid-stream does not bill the 1 placeholder token of message_start', async () => {
    const anthropic = await startUpstream((_request, res) =>
      anthropicStream(
        res,
        [
          anthropicMessageStart(30),
          { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
          { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: story } },
        ],
        { hang: true },
      ),
    );
    const { base, usage } = await startGateway({ anthropic });
    const client = new AbortController();
    const response = await post(base, '/v1/chat', ask('an', 'story'), client.signal);
    await readEvents(response, (event) => event.type === 'text_delta');
    client.abort();

    await anthropic.clientAborted;
    await eventually(() => usage.length === 1);
    expect(usage[0]).toMatchObject({
      status: 'cancelled',
      usage: { inputTokens: 30, cachedInputTokens: 0, cacheWriteInputTokens: 0, outputTokens: 500, estimated: true },
    });
  });

  it('Google: a disconnect mid-stream aborts the upstream call and records an estimate', async () => {
    const google = await startUpstream((_request, res) =>
      geminiStream(
        res,
        [
          {
            candidates: [{ content: { role: 'model', parts: [{ text: story }] }, index: 0 }],
            usageMetadata: { promptTokenCount: 20, candidatesTokenCount: 3 },
          },
        ],
        { hang: true },
      ),
    );
    const { base, usage } = await startGateway({ google });
    const client = new AbortController();
    const response = await post(base, '/v1/chat', ask('go', 'story'), client.signal);
    await readEvents(response, (event) => event.type === 'text_delta');
    client.abort();

    await google.clientAborted;
    await eventually(() => usage.length === 1);
    expect(usage[0]).toMatchObject({
      status: 'cancelled',
      usage: { inputTokens: 20, cachedInputTokens: 0, cacheWriteInputTokens: 0, outputTokens: 500, estimated: true },
    });
  });

  it('shutdown: running streams get a grace period, then end with shutting_down and a usage record', async () => {
    const openai = await startUpstream((_request, res) =>
      openAIStream(res, [{ choices: [{ index: 0, delta: { content: 'Long answer' }, finish_reason: null }] }], {
        hang: true,
      }),
    );
    const { base, usage, app, cancelRegistry } = await startGateway({ openai });
    const response = await post(base, '/v1/chat', ask('oa', 'long'));
    await readEvents(response, (event) => event.type === 'text_delta');

    const stopping = shutdown(app, cancelRegistry, 50);
    const rest = await readEvents(response);
    await stopping;

    expect(rest.at(-1)).toEqual({
      type: 'error',
      code: 'shutting_down',
      message: 'The gateway instance is restarting. Retry the request.',
    });
    expect(usage[0]).toMatchObject({ status: 'cancelled', errorCode: 'shutting_down' });
    await openai.clientAborted;
  });
});

describe('non-streaming requests', () => {
  it('a client disconnect aborts the upstream call (the only way to cancel without a request id)', async () => {
    const openai = await startUpstream((_request, res) =>
      openAIStream(res, [{ choices: [{ index: 0, delta: { content: 'Partial' }, finish_reason: null }] }], {
        hang: true,
      }),
    );
    const { base, usage } = await startGateway({ openai });
    const client = new AbortController();
    const pending = post(base, '/v1/chat', { ...ask('oa', 'long'), stream: false }, client.signal);
    await eventually(() => openai.requests.length === 1);
    client.abort();
    await expect(pending).rejects.toThrow();

    await openai.clientAborted;
    await eventually(() => usage.length === 1);
    // Whether the first chunk got through before the abort is a race: only the outcome is asserted.
    expect(usage[0]?.status).toBe('cancelled');
  });
});
