import { describe, expect, it } from 'vitest';
import { ProviderError, RequestAborted } from '../src/domain/errors.js';
import type { GatewayEvent } from '../src/domain/events.js';
import { type RunOutcome, runChat } from '../src/orchestrator/run.js';
import { type FakeStep, createScriptedAdapter, textReply, toolCallReply } from '../src/providers/fake.js';
import { ToolRegistry } from '../src/tools/registry.js';
import { ToolInputError } from '../src/tools/types.js';
import { DEFAULT_POLICY, fakeClock, model, recordingLogger, run, runDeps, textOf, types } from './helpers.js';

const overloaded = (provider = 'p1') => ({
  type: 'fail' as const,
  error: new ProviderError(provider, 'overloaded', 'upstream says: overloaded, account acct_secret'),
});

describe('runChat: plain answers', () => {
  it('streams text, then usage, then done', async () => {
    const adapter = createScriptedAdapter('p1', () => textReply('Hello there friend'));
    const { events, outcome } = await run({ chain: [model('m1')] }, runDeps([adapter]));

    expect(types(events)).toEqual(['text_delta', 'text_delta', 'text_delta', 'usage', 'done']);
    expect(textOf(events)).toBe('Hello there friend');
    expect(events.at(-1)).toEqual({ type: 'done', finishReason: 'stop' });
    expect(outcome).toMatchObject({ status: 'completed', model: 'm1', finishReason: 'stop' });
    // 10 input tokens at 1 USD/M + 3 output tokens at 2 USD/M = 16 micro-USD.
    expect(outcome.usage).toEqual({
      inputTokens: 10,
      cachedInputTokens: 0,
      cacheWriteInputTokens: 0,
      outputTokens: 3,
      reasoningTokens: 0,
      estimated: false,
    });
    expect(outcome.costMicroUsd).toBe(16);
  });

  it('caps max output tokens at the model limit', async () => {
    const adapter = createScriptedAdapter('p1', () => textReply('ok'));
    await run({ chain: [model('m1', { maxOutputTokens: 500 })], maxOutputTokens: 9000 }, runDeps([adapter]));
    await run({ chain: [model('m1', { maxOutputTokens: 500 })], maxOutputTokens: 200 }, runDeps([adapter]));
    expect(adapter.calls.map((call) => call.maxOutputTokens)).toEqual([500, 200]);
  });

  it('keeps the usage that arrives after the finish event (trailing usage chunk)', async () => {
    const adapter = createScriptedAdapter('p1', () => [
      { type: 'text', text: 'hi' },
      { type: 'finish', reason: 'stop' },
      {
        type: 'usage',
        usage: {
          inputTokens: 7,
          cachedInputTokens: 0,
          cacheWriteInputTokens: 0,
          outputTokens: 1,
          reasoningTokens: 0,
          estimated: false,
        },
      },
    ]);
    const { outcome } = await run({ chain: [model('m1')] }, runDeps([adapter]));
    expect(outcome.usage).toMatchObject({
      inputTokens: 7,
      cachedInputTokens: 0,
      cacheWriteInputTokens: 0,
      outputTokens: 1,
      estimated: false,
    });
  });

  it('keeps the last running usage total instead of summing them', async () => {
    const adapter = createScriptedAdapter('p1', () => [
      {
        type: 'usage',
        usage: {
          inputTokens: 5,
          cachedInputTokens: 0,
          cacheWriteInputTokens: 0,
          outputTokens: 1,
          reasoningTokens: 0,
          estimated: false,
        },
      },
      { type: 'text', text: 'hi' },
      {
        type: 'usage',
        usage: {
          inputTokens: 5,
          cachedInputTokens: 0,
          cacheWriteInputTokens: 0,
          outputTokens: 4,
          reasoningTokens: 0,
          estimated: false,
        },
      },
      { type: 'finish', reason: 'stop' },
    ]);
    const { outcome } = await run({ chain: [model('m1')] }, runDeps([adapter]));
    expect(outcome.usage).toMatchObject({
      inputTokens: 5,
      cachedInputTokens: 0,
      cacheWriteInputTokens: 0,
      outputTokens: 4,
    });
  });

  it('forwards reasoning as reasoning_delta', async () => {
    const adapter = createScriptedAdapter('p1', () => [{ type: 'reasoning', text: 'thinking' }, ...textReply('ok')]);
    const { events } = await run({ chain: [model('m1')] }, runDeps([adapter]));
    expect(events[0]).toEqual({ type: 'reasoning_delta', text: 'thinking' });
  });
});

describe('runChat: retries and failover', () => {
  it('fails over to the next model when the first fails before any output', async () => {
    const p1 = createScriptedAdapter('p1', () => [overloaded()]);
    const p2 = createScriptedAdapter('p2', () => textReply('from backup'));
    const time = fakeClock();
    const { events, outcome } = await run(
      { chain: [model('m1'), model('m2', { provider: 'p2' })] },
      runDeps([p1, p2], { clock: time.clock }),
    );

    expect(p1.calls).toHaveLength(2); // retried once (maxAttemptsPerModel = 2)
    expect(time.sleeps).toEqual([100]); // backoff base, jitter pinned to its maximum
    expect(events[0]).toEqual({ type: 'fallback', from: 'm1', to: 'm2', reason: 'overloaded' });
    expect(textOf(events)).toBe('from backup');
    expect(outcome).toMatchObject({ status: 'completed', model: 'm2' });
  });

  it('never fails over once text reached the client: the error ends the stream', async () => {
    const p1 = createScriptedAdapter('p1', () => [{ type: 'text', text: 'Partial ans' }, overloaded()]);
    const p2 = createScriptedAdapter('p2', () => textReply('other answer'));
    const { events, outcome } = await run({ chain: [model('m1'), model('m2', { provider: 'p2' })] }, runDeps([p1, p2]));

    expect(p1.calls).toHaveLength(1);
    expect(p2.calls).toHaveLength(0);
    expect(types(events)).toEqual(['text_delta', 'usage', 'error']);
    expect(events.at(-1)).toMatchObject({ type: 'error', code: 'upstream_unavailable' });
    expect(outcome.status).toBe('failed');
  });

  it('retries a call that failed after tool-call deltas only: nothing of it was shown', async () => {
    let calls = 0;
    const p1 = createScriptedAdapter('p1', () =>
      calls++ === 0
        ? [{ type: 'tool_call_delta', index: 0, id: 'c1', name: 'web_search' }, overloaded()]
        : textReply('ok'),
    );
    const { outcome } = await run({ chain: [model('m1')] }, runDeps([p1]));
    expect(p1.calls).toHaveLength(2);
    expect(outcome.status).toBe('completed');
  });

  it('does not retry nor fail over an invalid request', async () => {
    const p1 = createScriptedAdapter('p1', () => [
      { type: 'fail', error: new ProviderError('p1', 'invalid_request', 'context too long') },
    ]);
    const p2 = createScriptedAdapter('p2', () => textReply('never'));
    const { events } = await run({ chain: [model('m1'), model('m2', { provider: 'p2' })] }, runDeps([p1, p2]));
    expect(p1.calls).toHaveLength(1);
    expect(p2.calls).toHaveLength(0);
    expect(events.at(-1)).toMatchObject({ type: 'error', code: 'upstream_rejected' });
  });

  it('moves to the next model without retrying when the provider is out of credits', async () => {
    const p1 = createScriptedAdapter('p1', () => [
      { type: 'fail', error: new ProviderError('p1', 'quota_exhausted', 'billing') },
    ]);
    const p2 = createScriptedAdapter('p2', () => textReply('ok'));
    const { outcome } = await run({ chain: [model('m1'), model('m2', { provider: 'p2' })] }, runDeps([p1, p2]));
    expect(p1.calls).toHaveLength(1);
    expect(outcome.model).toBe('m2');
  });

  it('honours a short Retry-After, and skips to the next model when it is too long', async () => {
    const short = createScriptedAdapter('p1', (_call, n) =>
      n === 0
        ? [{ type: 'fail', error: new ProviderError('p1', 'rate_limit', 'slow down', { retryAfterMs: 300 }) }]
        : textReply('ok'),
    );
    const time = fakeClock();
    await run({ chain: [model('m1')] }, runDeps([short], { clock: time.clock }));
    expect(time.sleeps).toEqual([300]);

    const long = createScriptedAdapter('p1', () => [
      { type: 'fail', error: new ProviderError('p1', 'rate_limit', 'slow down', { retryAfterMs: 60_000 }) },
    ]);
    const p2 = createScriptedAdapter('p2', () => textReply('ok'));
    const time2 = fakeClock();
    const { outcome } = await run(
      { chain: [model('m1'), model('m2', { provider: 'p2' })] },
      runDeps([long, p2], { clock: time2.clock }),
    );
    expect(long.calls).toHaveLength(1);
    expect(time2.sleeps).toEqual([]);
    expect(outcome.model).toBe('m2');
  });

  it('abandons an attempt that sends nothing within the first-event timeout', async () => {
    const p1 = createScriptedAdapter('p1', () => [{ type: 'hang' }]);
    const p2 = createScriptedAdapter('p2', () => textReply('ok'));
    const { events, outcome } = await run(
      { chain: [model('m1'), model('m2', { provider: 'p2' })] },
      runDeps([p1, p2], { policy: { ...DEFAULT_POLICY, firstEventTimeoutMs: 20, maxAttemptsPerModel: 1 } }),
    );
    expect(events[0]).toEqual({ type: 'fallback', from: 'm1', to: 'm2', reason: 'timeout' });
    expect(outcome.model).toBe('m2');
  });

  it('treats a stream that ends without a finish reason as cut, and retries it', async () => {
    const p1 = createScriptedAdapter('p1', (_call, n) =>
      n === 0 ? [{ type: 'tool_call_delta', index: 0, id: 'x', name: 'web_search' }] : textReply('ok'),
    );
    const { outcome } = await run({ chain: [model('m1')] }, runDeps([p1]));
    expect(p1.calls).toHaveLength(2);
    expect(outcome.status).toBe('completed');
  });

  it('never leaks the provider message to the client', async () => {
    const p1 = createScriptedAdapter('p1', () => [overloaded()]);
    const { events } = await run(
      { chain: [model('m1')] },
      runDeps([p1], { policy: { ...DEFAULT_POLICY, maxAttemptsPerModel: 1 } }),
    );
    expect(JSON.stringify(events)).not.toContain('acct_secret');
    expect(events.at(-1)).toEqual({
      type: 'error',
      code: 'upstream_unavailable',
      message: 'The model provider is temporarily unavailable. Retry later.',
    });
  });
});

describe('runChat: tool loop', () => {
  it('accumulates fragmented tool calls, runs the tool and sends the result back', async () => {
    const adapter = createScriptedAdapter('p1', (_call, n) =>
      n === 0
        ? [
            { type: 'text', text: 'Let me check' },
            { type: 'tool_call_delta', index: 0, id: 'call_a', name: 'web_search' },
            { type: 'tool_call_delta', index: 0, argumentsDelta: '{"que' },
            { type: 'tool_call_delta', index: 0, argumentsDelta: 'ry":"tides"}' },
            { type: 'finish', reason: 'tool_calls' },
            {
              type: 'usage',
              usage: {
                inputTokens: 10,
                cachedInputTokens: 0,
                cacheWriteInputTokens: 0,
                outputTokens: 8,
                reasoningTokens: 0,
                estimated: false,
              },
            },
          ]
        : textReply('Tides are caused by the Moon [1].', 30),
    );
    const { events, outcome } = await run({ chain: [model('m1')] }, runDeps([adapter]));

    expect(types(events)).toEqual([
      'text_delta',
      'tool_started',
      'tool_finished',
      ...Array(7).fill('text_delta'),
      'usage',
      'done',
    ]);
    const finished = events.find((e) => e.type === 'tool_finished');
    expect(finished).toMatchObject({ callId: 'call_a', name: 'web_search', ok: true });
    expect(finished?.type === 'tool_finished' && finished.citations.map((c) => c.n)).toEqual([1, 2]);

    const second = adapter.calls[1]?.messages ?? [];
    expect(second.at(-2)).toMatchObject({
      role: 'assistant',
      content: 'Let me check',
      toolCalls: [{ id: 'call_a', name: 'web_search', arguments: '{"query":"tides"}' }],
    });
    expect(second.at(-1)).toMatchObject({ role: 'tool', toolCallId: 'call_a', name: 'web_search' });
    expect(second.at(-1)?.content).toContain('[1] About tides');

    // Separator between the text before the tool and the text after it.
    expect(textOf(events)).toBe('Let me check\n\nTides are caused by the Moon [1].');
    // Usage is summed over both calls.
    expect(outcome.usage).toMatchObject({
      inputTokens: 40,
      cachedInputTokens: 0,
      cacheWriteInputTokens: 0,
      outputTokens: 15,
    });
  });

  it('keeps citation numbers stable across tool turns', async () => {
    const adapter = createScriptedAdapter('p1', (_call, n) => {
      if (n === 0) return toolCallReply('c1', 'web_search', { query: 'first' });
      if (n === 1) return toolCallReply('c2', 'web_search', { query: 'second' });
      return textReply('done');
    });
    const { events } = await run({ chain: [model('m1')] }, runDeps([adapter]));
    const citations = events.flatMap((e) => (e.type === 'tool_finished' ? [e.citations] : []));
    expect(citations[0]?.map((c) => c.n)).toEqual([1, 2]);
    // The shared reference page keeps number 2; the new page gets number 3.
    expect(citations[1]?.map((c) => [c.n, c.url])).toEqual([
      [3, 'https://example.org/articles/second'],
      [2, 'https://example.com/reference'],
    ]);
  });

  it('stops with tool_limit when the model keeps calling tools', async () => {
    const adapter = createScriptedAdapter('p1', (_call, n) => toolCallReply(`c${n}`, 'web_search', { query: 'q' }));
    const { events, outcome } = await run(
      { chain: [model('m1')] },
      runDeps([adapter], { policy: { ...DEFAULT_POLICY, maxToolTurns: 2 } }),
    );
    expect(adapter.calls).toHaveLength(3);
    expect(events.filter((e) => e.type === 'tool_started')).toHaveLength(2);
    expect(events.at(-1)).toEqual({ type: 'done', finishReason: 'tool_limit' });
    expect(outcome.finishReason).toBe('tool_limit');
  });

  it('reports unknown tools and invalid arguments to the model instead of failing', async () => {
    const adapter = createScriptedAdapter('p1', (_call, n) => {
      if (n === 0) return toolCallReply('c1', 'no_such_tool', {});
      if (n === 1)
        return [
          { type: 'tool_call_delta', index: 0, id: 'c2', name: 'web_search', argumentsDelta: '{not json' },
          { type: 'finish', reason: 'tool_calls' },
        ];
      if (n === 2) return toolCallReply('c3', 'web_search', { query: '' });
      return textReply('fine');
    });
    const { events } = await run({ chain: [model('m1')] }, runDeps([adapter]));
    const results = (adapter.calls[3]?.messages ?? []).filter((m) => m.role === 'tool').map((m) => m.content);
    expect(results).toEqual([
      'Unknown tool "no_such_tool".',
      'Invalid arguments: expected a JSON object.',
      'Invalid arguments: expected {"query": "<1 to 300 characters>"}',
    ]);
    expect(events.filter((e) => e.type === 'tool_finished').every((e) => e.type === 'tool_finished' && !e.ok)).toBe(
      true,
    );
  });

  it('hides a tool crash from the model and logs it', async () => {
    const tools = new ToolRegistry([
      {
        spec: { name: 'boom', description: 'fails', parameters: { type: 'object' } },
        execute: async () => {
          throw new Error('database password in stack trace');
        },
      },
    ]);
    const adapter = createScriptedAdapter('p1', (_call, n) =>
      n === 0 ? toolCallReply('c1', 'boom', {}) : textReply('ok'),
    );
    const log = recordingLogger();
    await run({ chain: [model('m1')] }, runDeps([adapter], { tools, logger: log.logger }));
    expect(adapter.calls[1]?.messages.at(-1)?.content).toBe('The tool failed. Answer without it.');
    expect(log.entries.some((e) => e.message === 'tool failed')).toBe(true);
  });

  it('shows ToolInputError messages to the model', async () => {
    const tools = new ToolRegistry([
      {
        spec: { name: 'strict', description: '', parameters: { type: 'object' } },
        execute: async () => {
          throw new ToolInputError('field x is required');
        },
      },
    ]);
    const adapter = createScriptedAdapter('p1', (_call, n) =>
      n === 0 ? toolCallReply('c1', 'strict', {}) : textReply('ok'),
    );
    await run({ chain: [model('m1')] }, runDeps([adapter], { tools }));
    expect(adapter.calls[1]?.messages.at(-1)?.content).toBe('Invalid arguments: field x is required');
  });

  it('offers no tools when the request disables them, and treats a stray tool call as a stop', async () => {
    const adapter = createScriptedAdapter('p1', () => toolCallReply('c1', 'web_search', { query: 'x' }));
    const { events } = await run({ chain: [model('m1')], useTools: false }, runDeps([adapter]));
    expect(adapter.calls[0]?.tools).toEqual([]);
    expect(events.at(-1)).toEqual({ type: 'done', finishReason: 'stop' });
  });

  it('replays continuation state only to models that accept it', async () => {
    const script = (_call: unknown, n: number): FakeStep[] =>
      n === 0
        ? [...toolCallReply('c1', 'web_search', { query: 'q' }), { type: 'continuation', state: { sig: 's1' } }]
        : textReply('ok');

    const replaying = createScriptedAdapter('p1', script);
    await run({ chain: [model('m1')] }, runDeps([replaying]));
    expect(replaying.calls[1]?.messages.find((m) => m.role === 'assistant')).toMatchObject({
      continuation: { sig: 's1' },
    });

    const stripping = createScriptedAdapter('p1', script);
    await run({ chain: [model('m1', { replayContinuation: false })] }, runDeps([stripping]));
    expect(stripping.calls[1]?.messages.find((m) => m.role === 'assistant')).not.toHaveProperty('continuation');
  });

  it('stays on the model that answered for the following tool turns', async () => {
    const p1 = createScriptedAdapter('p1', () => [overloaded()]);
    const p2 = createScriptedAdapter('p2', (_call, n) =>
      n === 0 ? toolCallReply('c1', 'web_search', { query: 'q' }) : [overloaded('p2')],
    );
    const { events } = await run(
      { chain: [model('m1'), model('m2', { provider: 'p2' })] },
      runDeps([p1, p2], { policy: { ...DEFAULT_POLICY, maxAttemptsPerModel: 1 } }),
    );
    // The second turn fails on m2 and must not go back to m1: history holds m2's tool call ids.
    expect(p1.calls).toHaveLength(1);
    expect(events.filter((e) => e.type === 'fallback')).toHaveLength(1);
    expect(events.at(-1)).toMatchObject({ type: 'error' });
  });

  it('prices each call with its own model', async () => {
    const p1 = createScriptedAdapter('p1', () => [overloaded()]);
    const p2 = createScriptedAdapter('p2', () => textReply('one two', 1_000_000));
    const cheap = { inputMicroUsdPerMTok: 100, outputMicroUsdPerMTok: 100 };
    const { outcome } = await run(
      { chain: [model('m1'), model('m2', { provider: 'p2', pricing: cheap })] },
      runDeps([p1, p2], { policy: { ...DEFAULT_POLICY, maxAttemptsPerModel: 1 } }),
    );
    // m1 failed before any event: free. m2: 1M input tokens at 100 micro-USD/M, plus 2 output tokens.
    expect(outcome.costMicroUsd).toBe(101);
  });
});

describe('runChat: cancellation', () => {
  it('ends with a cancelled error and an estimated usage when the request is aborted mid-stream', async () => {
    const controller = new AbortController();
    const adapter = createScriptedAdapter('p1', () => [{ type: 'text', text: 'Once upon a time' }, { type: 'hang' }]);
    const events: GatewayEvent[] = [];
    let outcome: RunOutcome | undefined;
    for await (const event of runChat(
      {
        chain: [model('m1')],
        messages: [{ role: 'user', content: 'tell me a story' }],
        useTools: true,
        signal: controller.signal,
      },
      runDeps([adapter]),
      (o) => (outcome = o),
    )) {
      events.push(event);
      if (event.type === 'text_delta') controller.abort(new RequestAborted('cancelled'));
    }
    expect(events.at(-1)).toMatchObject({ type: 'error', code: 'cancelled' });
    expect(outcome?.status).toBe('cancelled');
    expect(outcome?.usage.estimated).toBe(true);
    expect(outcome?.usage.outputTokens).toBe(4); // "Once upon a time" = 16 characters
  });

  it('reports a deadline as deadline_exceeded', async () => {
    const controller = new AbortController();
    const adapter = createScriptedAdapter('p1', () => [{ type: 'hang' }]);
    setTimeout(() => controller.abort(new RequestAborted('deadline')), 10);
    const { events, outcome } = await run({ chain: [model('m1')], signal: controller.signal }, runDeps([adapter]));
    expect(events.at(-1)).toMatchObject({ type: 'error', code: 'deadline_exceeded' });
    expect(outcome.status).toBe('cancelled');
  });

  it('still settles when the consumer stops iterating (client gone)', async () => {
    const adapter = createScriptedAdapter('p1', () => textReply('a b c d e f'));
    let outcome: RunOutcome | undefined;
    const iterator = runChat(
      {
        chain: [model('m1')],
        messages: [{ role: 'user', content: 'hi' }],
        useTools: true,
        signal: new AbortController().signal,
      },
      runDeps([adapter]),
      (o) => (outcome = o),
    );
    await iterator.next();
    await iterator.return(undefined);
    expect(outcome?.status).toBe('cancelled');
    expect(outcome?.usage.estimated).toBe(true);
  });
});

describe('runChat: usage of interrupted calls', () => {
  it('keeps the reported input but not a lagging output total: takes the larger output', async () => {
    const controller = new AbortController();
    const long = 'x'.repeat(2000);
    // The prompt alone would be estimated at 100 tokens: the reported 30 is the real figure.
    const prompt = 'y'.repeat(400);
    // Like Anthropic: input and a placeholder output count first, the real output count at the end.
    const adapter = createScriptedAdapter('p1', () => [
      {
        type: 'usage',
        usage: {
          inputTokens: 30,
          cachedInputTokens: 0,
          cacheWriteInputTokens: 0,
          outputTokens: 1,
          reasoningTokens: 0,
          estimated: false,
        },
      },
      { type: 'text', text: long },
      { type: 'hang' },
    ]);
    let outcome: RunOutcome | undefined;
    for await (const event of runChat(
      {
        chain: [model('m1')],
        messages: [{ role: 'user', content: prompt }],
        useTools: true,
        signal: controller.signal,
      },
      runDeps([adapter]),
      (o) => (outcome = o),
    )) {
      if (event.type === 'text_delta') controller.abort(new RequestAborted('client_disconnected'));
    }
    expect(outcome?.usage).toEqual({
      inputTokens: 30,
      cachedInputTokens: 0,
      cacheWriteInputTokens: 0,
      outputTokens: 500,
      reasoningTokens: 0,
      estimated: true,
    });
  });

  it('estimates each call on the messages it was sent, not on the history that grew after it', async () => {
    // A compatible provider that never reports usage: every call is estimated.
    const silent = (steps: FakeStep[]) => steps.filter((step) => step.type !== 'usage');
    const prompt = 'p'.repeat(400); // 100 tokens
    const adapter = createScriptedAdapter('p1', (_call, n) =>
      silent(n === 0 ? toolCallReply('c1', 'web_search', { query: 'q' }) : textReply('done')),
    );
    const { outcome } = await run(
      { chain: [model('m1')], messages: [{ role: 'user', content: prompt }] },
      runDeps([adapter]),
    );

    // The adapter keeps seeing exactly what each call sent.
    expect(adapter.calls.map((call) => call.messages.length)).toEqual([1, 3]);
    const firstInput = 100;
    const secondInput = Math.ceil(
      (prompt.length +
        'web_search'.length +
        '{"query":"q"}'.length +
        (adapter.calls[1]?.messages[2]?.content.length ?? 0)) /
        4,
    );
    expect(outcome.usage.inputTokens).toBe(firstInput + secondInput);
  });
});

describe('runChat: tool call ids', () => {
  it('mints request-unique ids for calls that come without one', async () => {
    const noId = (query: string): FakeStep[] => [
      { type: 'tool_call_delta', index: 0, name: 'web_search', argumentsDelta: JSON.stringify({ query }) },
      { type: 'finish', reason: 'tool_calls' },
    ];
    const adapter = createScriptedAdapter('p1', (_call, n) => (n < 2 ? noId(`q${n}`) : textReply('ok')));
    const { events } = await run({ chain: [model('m1')] }, runDeps([adapter]));
    const ids = events.flatMap((e) => (e.type === 'tool_started' ? [e.callId] : []));
    expect(ids).toEqual(['local_0_0', 'local_1_0']);
  });
});

describe('runChat: first-event watchdog', () => {
  it('labels a quietly ended stream as a timeout when the watchdog fired', async () => {
    // Some SDKs end their iterator without throwing when aborted.
    const quiet = {
      provider: 'p1',
      async *stream(_call: unknown, signal: AbortSignal) {
        await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
        yield* []; // ends without a single event
      },
    };
    const p2 = createScriptedAdapter('p2', () => textReply('ok'));
    const { events } = await run(
      { chain: [model('m1'), model('m2', { provider: 'p2' })] },
      runDeps([quiet, p2], { policy: { ...DEFAULT_POLICY, firstEventTimeoutMs: 20, maxAttemptsPerModel: 1 } }),
    );
    expect(events[0]).toEqual({ type: 'fallback', from: 'm1', to: 'm2', reason: 'timeout' });
  });

  it('uses the per-model first-event timeout when the catalog sets one', async () => {
    const slow = createScriptedAdapter('p1', () => [{ type: 'hang' }]);
    const p2 = createScriptedAdapter('p2', () => textReply('ok'));
    const started = Date.now();
    await run(
      { chain: [model('m1', { firstEventTimeoutMs: 150 }), model('m2', { provider: 'p2' })] },
      runDeps([slow, p2], { policy: { ...DEFAULT_POLICY, firstEventTimeoutMs: 10, maxAttemptsPerModel: 1 } }),
    );
    expect(Date.now() - started).toBeGreaterThanOrEqual(140);
  });
});

describe('runChat: configuration failures', () => {
  it('fails over when a model is no longer served (404), and reports it as a gateway problem', async () => {
    const p1 = createScriptedAdapter('p1', () => [
      { type: 'fail', error: new ProviderError('p1', 'model_unavailable', 'model not found') },
    ]);
    const p2 = createScriptedAdapter('p2', () => textReply('ok'));
    const { events } = await run({ chain: [model('m1'), model('m2', { provider: 'p2' })] }, runDeps([p1, p2]));
    expect(p1.calls).toHaveLength(1);
    expect(events[0]).toEqual({ type: 'fallback', from: 'm1', to: 'm2', reason: 'model_unavailable' });

    const alone = createScriptedAdapter('p1', () => [
      { type: 'fail', error: new ProviderError('p1', 'model_unavailable', 'model not found') },
    ]);
    const { events: failed } = await run({ chain: [model('m1')] }, runDeps([alone]));
    expect(failed.at(-1)).toMatchObject({ type: 'error', code: 'upstream_misconfigured' });
  });

  it('counts the input of a call the gateway abandoned before any event (estimated)', async () => {
    const controller = new AbortController();
    const adapter = createScriptedAdapter('p1', () => [{ type: 'hang' }]);
    setTimeout(() => controller.abort(new RequestAborted('cancelled')), 10);
    const { outcome } = await run(
      { chain: [model('m1')], messages: [{ role: 'user', content: 'q'.repeat(40) }], signal: controller.signal },
      runDeps([adapter]),
    );
    expect(outcome.usage).toEqual({
      inputTokens: 10,
      cachedInputTokens: 0,
      cacheWriteInputTokens: 0,
      outputTokens: 0,
      reasoningTokens: 0,
      estimated: true,
    });

    const rejected = createScriptedAdapter('p1', () => [
      { type: 'fail', error: new ProviderError('p1', 'invalid_request', 'bad') },
    ]);
    const { outcome: free } = await run({ chain: [model('m1')] }, runDeps([rejected]));
    expect(free.usage).toEqual({
      inputTokens: 0,
      cachedInputTokens: 0,
      cacheWriteInputTokens: 0,
      outputTokens: 0,
      reasoningTokens: 0,
      estimated: false,
    });
  });
});

describe('runChat: cache figures of interrupted calls', () => {
  it('keeps the reported cache reads and writes when the call is cut', async () => {
    const controller = new AbortController();
    const adapter = createScriptedAdapter('p1', () => [
      {
        type: 'usage',
        usage: {
          inputTokens: 1000,
          cachedInputTokens: 700,
          cacheWriteInputTokens: 200,
          outputTokens: 1,
          reasoningTokens: 0,
          estimated: false,
        },
      },
      { type: 'text', text: 'partial' },
      { type: 'hang' },
    ]);
    let outcome: RunOutcome | undefined;
    for await (const event of runChat(
      { chain: [model('m1')], messages: [{ role: 'user', content: 'hi' }], useTools: true, signal: controller.signal },
      runDeps([adapter]),
      (o) => (outcome = o),
    )) {
      if (event.type === 'text_delta') controller.abort(new RequestAborted('client_disconnected'));
    }
    expect(outcome?.usage).toMatchObject({ inputTokens: 1000, cachedInputTokens: 700, cacheWriteInputTokens: 200 });
  });
});
