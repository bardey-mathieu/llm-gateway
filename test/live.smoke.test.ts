import type { AddressInfo } from 'node:net';
import type { FastifyInstance } from 'fastify';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { systemClock } from '../src/clock.js';
import type { GatewayEvent } from '../src/domain/events.js';
import { buildApp } from '../src/http/app.js';
import { ApiKeyAuth, sha256 } from '../src/http/auth.js';
import { CancelRegistry, InMemoryCancelBus } from '../src/http/cancel.js';
import { SlidingWindowRateLimiter } from '../src/http/rate-limit.js';
import { createAdapters } from '../src/providers/factory.js';
import { type Catalog, loadCatalog } from '../src/registry/catalog.js';
import { ModelRegistry } from '../src/registry/registry.js';
import { ToolRegistry } from '../src/tools/registry.js';
import { createWebSearchTool, fakeSearchBackend } from '../src/tools/web-search.js';
import type { UsageRecord } from '../src/usage/sink.js';

/**
 * Live check of the catalog against the real providers: model ids exist, keys authenticate, each
 * SDK streams through the gateway, a tool round replays its continuation, usage is reported (not
 * estimated) and cancellation stops the call. Run with `npm run smoke`; it costs a few cents.
 *
 * Provider keys are read from the environment and never printed. Upstream error messages are
 * printed with anything that looks like a key or an organization id masked.
 */

const CATALOG_FILE = process.env.SMOKE_MODELS_FILE ?? 'config/models.example.json';
const KEY = 'smoke-key';

const source = await loadCatalog(CATALOG_FILE);
const keyed = (provider: string) => {
  const config = source.providers[provider];
  return config !== undefined && (config.kind === 'fake' || Boolean(process.env[config.apiKeyEnv]));
};

/**
 * Only the providers whose key is set, and no fallbacks: a model that fails must fail the test,
 * not be hidden by the next model of its chain. Aliases go too, they may point at removed models.
 */
const catalog: Catalog = {
  providers: Object.fromEntries(Object.entries(source.providers).filter(([name]) => keyed(name))),
  models: Object.fromEntries(
    Object.entries(source.models)
      .filter(([, model]) => keyed(model.provider))
      .map(([id, model]) => [id, { ...model, fallbacks: [] }]),
  ),
  aliases: { permanent: {}, scheduled: [] },
};

const upstreamErrors: string[] = [];
const usage: UsageRecord[] = [];
const costs: Array<{ test: string; record: UsageRecord }> = [];
const skipped: string[] = [];
const cancelBus = new InMemoryCancelBus();
let app: FastifyInstance;
let base = '';

beforeAll(async () => {
  app = buildApp({
    registry: new ModelRegistry(catalog, systemClock),
    run: {
      adapters: createAdapters(catalog.providers, (name) => process.env[name] || undefined),
      tools: new ToolRegistry([createWebSearchTool(fakeSearchBackend)]),
      clock: systemClock,
      policy: {
        maxToolTurns: 3,
        // One attempt: a smoke test reports what the provider does, retries would hide flakiness.
        maxAttemptsPerModel: 1,
        backoffBaseMs: 250,
        backoffMaxMs: 1_000,
        firstEventTimeoutMs: 120_000,
        toolTimeoutMs: 5_000,
      },
    },
    auth: new ApiKeyAuth([{ id: 'smoke', sha256: sha256(KEY).toString('hex') }]),
    rateLimiter: new SlidingWindowRateLimiter(1_000, 60_000, systemClock),
    cancelBus,
    cancelRegistry: new CancelRegistry(cancelBus),
    usageSink: { record: (record) => usage.push(record) },
    clock: systemClock,
    requestTimeoutMs: 170_000,
    sseHeartbeatMs: 60_000,
    // The public error says only "upstream_misconfigured"; the cause is in the log. Keep the
    // provider's message, masked, so a failure can be diagnosed from the test output.
    logger: { level: 'warn', stream: { write: (line: string) => upstreamErrors.push(describeLogLine(line)) } },
  });
  await app.listen({ port: 0, host: '127.0.0.1' });
  base = `http://127.0.0.1:${(app.server.address() as AddressInfo).port}`;
});

afterAll(async () => {
  await app?.close();
  report();
});

for (const [id, model] of Object.entries(source.models)) {
  const provider = source.providers[model.provider];
  const label = `${id} (${model.provider}: ${model.providerModel})`;
  const keyName = provider && provider.kind !== 'fake' ? provider.apiKeyEnv : '';

  describe.skipIf(!keyed(model.provider))(label, () => {
    it('streams an answer with usage reported by the provider', async () => {
      const events = await chat(id, 'Reply with the single word: pong');
      expectDone(events);
      expect(textOf(events).toLowerCase()).toContain('pong');
      const reported = usageOf(events);
      expect(reported.usage.estimated).toBe(false);
      expect(reported.usage.inputTokens).toBeGreaterThan(0);
      expect(reported.usage.outputTokens).toBeGreaterThan(0);
      expect(reported.costMicroUsd).toBeGreaterThan(0);
    });

    it('runs a tool round and answers from its result', async () => {
      const events = await chat(
        id,
        "Use the web_search tool to look up 'tide tables', then answer in one sentence, citing the source with its [n] marker.",
      );
      const trace = traceOf(events);
      expectDone(events, trace);
      expect(
        events.some((e) => e.type === 'tool_started' && e.name === 'web_search'),
        trace,
      ).toBe(true);
      expect(
        events.some((e) => e.type === 'tool_finished' && e.ok),
        trace,
      ).toBe(true);
      // The second call carried the tool result (and, where the provider requires it, the replayed
      // reasoning): an answer means the provider accepted that history.
      expect(textOf(events), trace).toMatch(/\[\d+\]/);
      expect(usageOf(events).usage.estimated).toBe(false);
    });

    it('stops the upstream call when the client disconnects, and records the usage', async () => {
      const before = usage.length;
      const errorsBefore = upstreamErrors.length;
      const client = new AbortController();
      const response = await post(id, 'Count from 1 to 400, one number per line, nothing else.', client.signal);
      const head = await readEvents(response, (event) => event.type === 'text_delta' || event.type === 'error');
      client.abort();
      failOnError(id, head, errorsBefore);

      await eventually(() => usage.length > before, 15_000);
      const record = usage.at(-1);
      expect(record).toMatchObject({ model: id, status: 'cancelled' });
      expect(record?.usage.outputTokens).toBeGreaterThan(0);
    });
  });

  if (!keyed(model.provider)) skipped.push(`${label}: ${keyName} not set`);
}

// Without it, a run with no key at all would skip everything and exit green.
it('has a key for at least one provider', () => {
  expect(Object.keys(catalog.models).length, `no provider key set:\n${skipped.join('\n')}`).toBeGreaterThan(0);
});

// --- helpers ---------------------------------------------------------------------------------

function post(model: string, content: string, signal?: AbortSignal) {
  return fetch(`${base}/v1/chat`, {
    method: 'POST',
    headers: { authorization: `Bearer ${KEY}`, 'content-type': 'application/json' },
    body: JSON.stringify({ model, messages: [{ role: 'user', content }] }),
    ...(signal && { signal }),
  });
}

async function chat(model: string, content: string): Promise<GatewayEvent[]> {
  const errorsBefore = upstreamErrors.length;
  const response = await post(model, content);
  expect(response.status, await bodyIfError(response)).toBe(200);
  const events = await readEvents(response);
  failOnError(model, events, errorsBefore);
  const meta = events[0];
  if (meta?.type !== 'meta') throw new Error('expected meta first');
  // The usage record may land just after the terminal event reached the client.
  await eventually(() => usage.some((r) => r.requestId === meta.requestId), 5_000);
  const record = usage.find((r) => r.requestId === meta.requestId);
  if (record) costs.push({ test: content.slice(0, 30), record });
  return events;
}

/** Turns a gateway error event into a failure that shows the provider's (masked) message. */
function failOnError(model: string, events: GatewayEvent[], errorsBefore: number) {
  const last = events.at(-1);
  if (last?.type !== 'error') return;
  // The orchestrator and the route both log a failed call: show each cause once.
  const causes = [...new Set(upstreamErrors.slice(errorsBefore))].join('\n') || '  (no upstream error logged)';
  throw new Error(`${model}: ${last.code} — ${last.message}\n${causes}`);
}

async function bodyIfError(response: Response): Promise<string> {
  return response.status === 200 ? '' : await response.clone().text();
}

async function readEvents(response: Response, stop: (event: GatewayEvent) => boolean = () => false) {
  const reader = response.body?.getReader();
  if (!reader) throw new Error('no body');
  const decoder = new TextDecoder();
  const events: GatewayEvent[] = [];
  let buffer = '';
  for (;;) {
    let end: number;
    while ((end = buffer.indexOf('\n\n')) !== -1) {
      const data = buffer
        .slice(0, end)
        .split('\n')
        .find((line) => line.startsWith('data: '));
      buffer = buffer.slice(end + 2);
      if (!data) continue;
      const event = JSON.parse(data.slice(6)) as GatewayEvent;
      events.push(event);
      if (stop(event)) return events;
    }
    const { done, value } = await reader.read();
    if (done) return events;
    buffer += decoder.decode(value, { stream: true });
  }
}

function expectDone(events: GatewayEvent[], trace?: string) {
  expect(
    events.some((e) => e.type === 'fallback'),
    trace,
  ).toBe(false);
  expect(events.at(-1)?.type, trace).toBe('done');
}

const textOf = (events: GatewayEvent[]) => events.map((e) => (e.type === 'text_delta' ? e.text : '')).join('');

/**
 * What the gateway sent, for a failure message: event types (repeats collapsed), finish reason and
 * answer text. Tells "the model did not call the tool" from "the gateway lost the call".
 */
function traceOf(events: GatewayEvent[]): string {
  const runs: { label: string; count: number }[] = [];
  for (const event of events) {
    const label =
      event.type === 'done'
        ? `done(${event.finishReason})`
        : event.type === 'tool_finished'
          ? `tool_finished(${event.ok ? 'ok' : 'failed'})`
          : event.type;
    const last = runs.at(-1);
    if (last?.label === label) last.count += 1;
    else runs.push({ label, count: 1 });
  }
  const types = runs.map(({ label, count }) => (count > 1 ? `${label}×${count}` : label));
  return `events: ${types.join(', ')}\ntext: ${JSON.stringify(textOf(events).slice(0, 400))}`;
}

function usageOf(events: GatewayEvent[]) {
  const event = events.find((e) => e.type === 'usage');
  if (event?.type !== 'usage') throw new Error('no usage event');
  return event;
}

async function eventually(check: () => boolean, timeoutMs: number) {
  const start = Date.now();
  while (!check()) {
    if (Date.now() - start > timeoutMs) throw new Error('condition not met in time');
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
}

/** Keeps the message, type and status of a logged error; masks anything that looks like a secret. */
function describeLogLine(line: string): string {
  try {
    const entry = JSON.parse(line) as { msg?: string; err?: { type?: string; message?: string; status?: number } };
    const err = entry.err;
    const text = err
      ? `${err.type ?? 'Error'}${err.status ? ` ${err.status}` : ''}: ${withoutRepeatedCause(err.message ?? '')}`
      : entry.msg;
    return `  upstream: ${mask(text ?? '')}`;
  } catch {
    return `  log: ${mask(line.slice(0, 300))}`;
  }
}

/** pino appends the cause's message to the error's; ours wraps the SDK error with the same text. */
function withoutRepeatedCause(message: string): string {
  const parts = message.split(': ');
  const half = parts.length / 2;
  const head = parts.slice(0, half).join(': ');
  return Number.isInteger(half) && head === parts.slice(half).join(': ') ? head : message;
}

function mask(text: string): string {
  return text
    .replace(/\b(sk|pk|rk)-[A-Za-z0-9_-]{8,}/g, '$1-***')
    .replace(/\bAIza[0-9A-Za-z_-]{20,}/g, 'AIza***')
    .replace(/\borg-[A-Za-z0-9]+/g, 'org-***')
    .replace(/\bproj_[A-Za-z0-9]+/g, 'proj_***');
}

/** Summary to compare with each provider's usage dashboard. Written to stdout, never a key. */
function report() {
  const lines = ['', 'Smoke summary (compare with each provider dashboard):'];
  for (const { test, record } of costs) {
    const u = record.usage;
    lines.push(
      `  ${record.model.padEnd(16)} ${test.padEnd(32)} in ${u.inputTokens} (cache read ${u.cachedInputTokens}, ` +
        `write ${u.cacheWriteInputTokens}) out ${u.outputTokens} (reasoning ${u.reasoningTokens}) ` +
        `${(record.costMicroUsd / 1_000_000).toFixed(6)} USD in ${record.durationMs} ms`,
    );
  }
  for (const record of usage.filter((r) => r.status === 'cancelled')) {
    lines.push(
      `  ${record.model.padEnd(16)} cancelled after the first token: out ${record.usage.outputTokens}` +
        ` (${record.usage.estimated ? 'estimated' : 'reported'})`,
    );
  }
  for (const line of skipped) lines.push(`  skipped ${line}`);
  process.stdout.write(`${lines.join('\n')}\n`);
}
