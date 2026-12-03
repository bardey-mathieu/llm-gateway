import { afterEach, describe, expect, it } from 'vitest';
import { ProviderError } from '../src/domain/errors.js';
import type { GatewayEvent } from '../src/domain/events.js';
import { buildApp } from '../src/http/app.js';
import { ApiKeyAuth, sha256 } from '../src/http/auth.js';
import { CancelRegistry, InMemoryCancelBus } from '../src/http/cancel.js';
import { SlidingWindowRateLimiter } from '../src/http/rate-limit.js';
import { type ScriptedAdapter, createScriptedAdapter, textReply, toolCallReply } from '../src/providers/fake.js';
import { ModelRegistry } from '../src/registry/registry.js';
import type { ToolRegistry } from '../src/tools/registry.js';
import type { UsageRecord } from '../src/usage/sink.js';
import { DEFAULT_POLICY, fakeClock, runDeps } from './helpers.js';

const KEY = 'test-key-123';
const auth = { authorization: `Bearer ${KEY}` };
const apps: Array<{ close(): Promise<unknown> }> = [];
afterEach(async () => {
  await Promise.all(apps.splice(0).map((app) => app.close()));
});

function setup(options: { adapters?: ScriptedAdapter[]; rateLimit?: number; tools?: ToolRegistry } = {}) {
  const adapters = options.adapters ?? [createScriptedAdapter('p1', () => textReply('Hello world'))];
  const time = fakeClock();
  const registry = ModelRegistry.fromInput(
    {
      providers: { p1: { kind: 'fake' }, p2: { kind: 'fake' } },
      models: {
        main: {
          provider: 'p1',
          providerModel: 'main-upstream',
          pricing: { inputMicroUsdPerMTok: 1_000_000, outputMicroUsdPerMTok: 1_000_000 },
          maxOutputTokens: 100,
          fallbacks: ['backup'],
        },
        backup: {
          provider: 'p2',
          providerModel: 'backup-upstream',
          pricing: { inputMicroUsdPerMTok: 1, outputMicroUsdPerMTok: 1 },
          maxOutputTokens: 100,
        },
      },
      aliases: { permanent: { latest: 'main' }, scheduled: [] },
    },
    time.clock,
  );
  const bus = new InMemoryCancelBus();
  const usage: UsageRecord[] = [];
  const app = buildApp({
    registry,
    run: runDeps(adapters, {
      policy: { ...DEFAULT_POLICY, maxAttemptsPerModel: 1 },
      ...(options.tools && { tools: options.tools }),
    }),
    auth: new ApiKeyAuth([{ id: 'team-a', sha256: sha256(KEY).toString('hex') }]),
    rateLimiter: new SlidingWindowRateLimiter(options.rateLimit ?? 100, 60_000, time.clock),
    cancelBus: bus,
    cancelRegistry: new CancelRegistry(bus),
    usageSink: { record: (record) => usage.push(record) },
    clock: time.clock,
    requestTimeoutMs: 10_000,
    sseHeartbeatMs: 60_000,
  });
  apps.push(app);
  return { app, usage };
}

function parseSse(body: string): GatewayEvent[] {
  return body
    .split('\n\n')
    .filter((frame) => frame.startsWith('event: '))
    .map((frame) => JSON.parse(frame.split('\n')[1]?.slice('data: '.length) ?? '') as GatewayEvent);
}

const chat = (body: object) => ({ method: 'POST' as const, url: '/v1/chat', headers: auth, payload: body });
const hello = { model: 'latest', messages: [{ role: 'user', content: 'Hi' }] };

describe('POST /v1/chat (stream)', () => {
  it('streams meta, content, usage and done, with the request id as a header', async () => {
    const { app, usage } = setup();
    const response = await app.inject(chat(hello));

    expect(response.statusCode).toBe(200);
    expect(response.headers['content-type']).toBe('text/event-stream; charset=utf-8');
    const events = parseSse(response.body);
    expect(events.map((e) => e.type)).toEqual(['meta', 'text_delta', 'text_delta', 'usage', 'done']);
    const meta = events[0];
    expect(meta).toMatchObject({ type: 'meta', protocol: 1 });
    expect(meta?.type === 'meta' && meta.requestId).toBe(response.headers['x-request-id']);
    expect(events[3]).toMatchObject({ type: 'usage', model: 'main', costMicroUsd: 12 });

    expect(usage).toHaveLength(1);
    expect(usage[0]).toMatchObject({ keyId: 'team-a', model: 'main', status: 'completed', finishReason: 'stop' });
  });

  it('reports a failover in the stream and bills the model that answered', async () => {
    const p1 = createScriptedAdapter('p1', () => [{ type: 'fail', error: new ProviderError('p1', 'server', 'boom') }]);
    const p2 = createScriptedAdapter('p2', () => textReply('backup here'));
    const { app, usage } = setup({ adapters: [p1, p2] });
    const events = parseSse((await app.inject(chat(hello))).body);
    expect(events[1]).toEqual({ type: 'fallback', from: 'main', to: 'backup', reason: 'server' });
    expect(usage[0]).toMatchObject({ model: 'backup', status: 'completed' });
  });

  it('ends with an error event that hides the provider message', async () => {
    const p1 = createScriptedAdapter('p1', () => [
      { type: 'fail', error: new ProviderError('p1', 'invalid_request', 'org org-42 exceeded context') },
    ]);
    const { app, usage } = setup({ adapters: [p1] });
    const response = await app.inject(chat(hello));
    expect(response.body).not.toContain('org-42');
    expect(parseSse(response.body).at(-1)).toEqual({
      type: 'error',
      code: 'upstream_rejected',
      message: 'The model provider rejected the request.',
    });
    expect(usage[0]).toMatchObject({ status: 'failed', errorCode: 'upstream_rejected' });
  });
});

describe('POST /v1/chat (non-stream)', () => {
  it('returns the aggregated answer with citations and tool calls', async () => {
    const p1 = createScriptedAdapter('p1', (_call, n) =>
      n === 0 ? toolCallReply('c1', 'web_search', { query: 'tides' }) : textReply('The Moon [1].'),
    );
    const { app } = setup({ adapters: [p1] });
    const response = await app.inject(chat({ ...hello, stream: false }));
    expect(response.statusCode).toBe(200);
    const body = response.json();
    expect(body).toMatchObject({
      model: 'main',
      text: 'The Moon [1].',
      finishReason: 'stop',
      tools: [{ callId: 'c1', name: 'web_search', ok: true }],
      fallbacks: [],
    });
    expect(body.citations.map((c: { n: number }) => c.n)).toEqual([1, 2]);
    expect(body.requestId).toBe(response.headers['x-request-id']);
  });

  it('maps a failure to its HTTP status', async () => {
    const p1 = createScriptedAdapter('p1', () => [
      { type: 'fail', error: new ProviderError('p1', 'auth', 'bad key sk-123') },
    ]);
    const p2 = createScriptedAdapter('p2', () => [
      { type: 'fail', error: new ProviderError('p2', 'auth', 'bad key sk-456') },
    ]);
    const { app } = setup({ adapters: [p1, p2] });
    const response = await app.inject(chat({ ...hello, stream: false }));
    expect(response.statusCode).toBe(502);
    expect(response.json()).toMatchObject({ error: { code: 'upstream_misconfigured' } });
    expect(response.body).not.toContain('sk-');
  });
});

describe('request validation and access control', () => {
  it('rejects missing or wrong API keys', async () => {
    const { app } = setup();
    expect((await app.inject({ method: 'POST', url: '/v1/chat', payload: hello })).statusCode).toBe(401);
    const wrong = await app.inject({ method: 'GET', url: '/v1/models', headers: { authorization: 'Bearer nope' } });
    expect(wrong.statusCode).toBe(401);
    expect(wrong.json()).toEqual({ error: { code: 'unauthorized', message: 'Missing or invalid API key.' } });
  });

  it('rate limits per key with Retry-After', async () => {
    const { app } = setup({ rateLimit: 1 });
    expect((await app.inject({ method: 'GET', url: '/v1/models', headers: auth })).statusCode).toBe(200);
    const limited = await app.inject({ method: 'GET', url: '/v1/models', headers: auth });
    expect(limited.statusCode).toBe(429);
    expect(limited.headers['retry-after']).toBe('60');
  });

  it.each([
    ['no messages', { model: 'main', messages: [] }],
    ['a tool message from the client', { model: 'main', messages: [{ role: 'tool', content: 'x' }] }],
    ['an unknown field', { ...hello, temperature: 2 }],
    ['an empty message', { model: 'main', messages: [{ role: 'user', content: '' }] }],
  ])('rejects a body with %s', async (_name, body) => {
    const { app } = setup();
    const response = await app.inject(chat(body));
    expect(response.statusCode).toBe(400);
    expect(response.json().error.code).toBe('invalid_body');
  });

  it('rejects malformed JSON with the same error shape', async () => {
    const { app } = setup();
    const response = await app.inject({
      method: 'POST',
      url: '/v1/chat',
      headers: { ...auth, 'content-type': 'application/json' },
      payload: '{"model":',
    });
    expect(response.statusCode).toBe(400);
    expect(response.json().error.code).toBe('invalid_request');
  });

  it('answers 404 for an unknown model', async () => {
    const { app } = setup();
    const response = await app.inject(chat({ ...hello, model: 'gpt-imaginary' }));
    expect(response.statusCode).toBe(404);
    expect(response.json().error.code).toBe('unknown_model');
  });
});

describe('other routes', () => {
  it('lists models and aliases', async () => {
    const { app } = setup();
    const response = await app.inject({ method: 'GET', url: '/v1/models', headers: auth });
    expect(response.json()).toEqual({ models: ['backup', 'latest', 'main'] });
  });

  it('accepts cancel requests without revealing whether the id exists', async () => {
    const { app } = setup();
    const response = await app.inject({ method: 'POST', url: '/v1/requests/whatever/cancel', headers: auth });
    expect(response.statusCode).toBe(202);
    expect(response.json()).toEqual({ status: 'accepted' });
  });

  it('serves the health check without authentication', async () => {
    const { app } = setup();
    expect((await app.inject({ method: 'GET', url: '/healthz' })).json()).toEqual({ status: 'ok' });
  });
});

describe('robustness of the streaming response', () => {
  it('still ends the SSE response when the run itself throws before its terminal event', async () => {
    // A programming error inside the run (here: a broken tool registry) escapes runChat.
    const broken = {
      specs: () => {
        throw new Error('bug');
      },
      get: () => undefined,
    } as unknown as ToolRegistry;
    const { app } = setup({ tools: broken });
    // inject() only resolves once the response has ended: a hanging response would time out here.
    const response = await app.inject(chat(hello));
    expect(parseSse(response.body).map((e) => e.type)).toEqual(['meta']);
  });
});
