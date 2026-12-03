import type { Clock } from '../src/clock.js';
import type { GatewayEvent } from '../src/domain/events.js';
import type { Logger } from '../src/logger.js';
import { type RunDeps, type RunInput, type RunOutcome, type RunPolicy, runChat } from '../src/orchestrator/run.js';
import type { ProviderAdapter } from '../src/providers/types.js';
import type { ModelDefinition } from '../src/registry/registry.js';
import { ToolRegistry } from '../src/tools/registry.js';
import { createWebSearchTool, fakeSearchBackend } from '../src/tools/web-search.js';

/** Clock whose time only moves when told to; `sleep` advances it instantly and records the delay. */
export function fakeClock(start = Date.parse('2026-06-01T00:00:00Z')) {
  let now = start;
  const sleeps: number[] = [];
  const clock: Clock = {
    now: () => now,
    sleep: async (ms, signal) => {
      if (signal.aborted) throw signal.reason;
      sleeps.push(ms);
      now += ms;
    },
  };
  return {
    clock,
    sleeps,
    set: (at: number) => {
      now = at;
    },
    advance: (ms: number) => {
      now += ms;
    },
  };
}

export function model(id: string, overrides: Partial<ModelDefinition> = {}): ModelDefinition {
  return {
    id,
    provider: 'p1',
    providerModel: `${id}-upstream`,
    pricing: { inputMicroUsdPerMTok: 1_000_000, outputMicroUsdPerMTok: 2_000_000 },
    maxOutputTokens: 1000,
    tools: true,
    replayContinuation: true,
    extraParams: {},
    fallbacks: [],
    ...overrides,
  };
}

export const DEFAULT_POLICY: RunPolicy = {
  maxToolTurns: 3,
  maxAttemptsPerModel: 2,
  backoffBaseMs: 100,
  backoffMaxMs: 1000,
  firstEventTimeoutMs: 5000,
  toolTimeoutMs: 5000,
};

export function recordingLogger() {
  const entries: Array<{ level: string; fields: object; message: string }> = [];
  const log =
    (level: string) =>
    (fields: object, message: string): void => {
      entries.push({ level, fields, message });
    };
  const logger: Logger = { info: log('info'), warn: log('warn'), error: log('error') };
  return { logger, entries };
}

export function runDeps(adapters: ProviderAdapter[], overrides: Partial<RunDeps> = {}): RunDeps {
  return {
    adapters: new Map(adapters.map((adapter) => [adapter.provider, adapter])),
    tools: new ToolRegistry([createWebSearchTool(fakeSearchBackend)]),
    clock: fakeClock().clock,
    policy: DEFAULT_POLICY,
    logger: recordingLogger().logger,
    random: () => 1,
    ...overrides,
  };
}

/** Runs to completion and returns every event plus the settled outcome. */
export async function run(
  input: Partial<RunInput> & Pick<RunInput, 'chain'>,
  deps: RunDeps,
): Promise<{ events: GatewayEvent[]; outcome: RunOutcome }> {
  const events: GatewayEvent[] = [];
  let outcome: RunOutcome | undefined;
  const fullInput: RunInput = {
    messages: [{ role: 'user', content: 'hello' }],
    useTools: true,
    signal: new AbortController().signal,
    ...input,
  };
  for await (const event of runChat(fullInput, deps, (o) => (outcome = o))) events.push(event);
  if (!outcome) throw new Error('onSettled was not called');
  return { events, outcome };
}

export function textOf(events: GatewayEvent[]): string {
  return events.map((event) => (event.type === 'text_delta' ? event.text : '')).join('');
}

export function types(events: GatewayEvent[]): string[] {
  return events.map((event) => event.type);
}

export async function collect<T>(iterable: AsyncIterable<T>): Promise<T[]> {
  const items: T[] = [];
  for await (const item of iterable) items.push(item);
  return items;
}

export async function* fromArray<T>(items: readonly T[]): AsyncGenerator<T> {
  for (const item of items) yield item;
}
