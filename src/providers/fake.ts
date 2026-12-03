import type { ProviderEvent } from '../domain/events.js';
import { ProviderError } from '../domain/errors.js';
import type { ModelCall, ProviderAdapter } from './types.js';

/** One step of a scripted model call. */
export type FakeStep =
  | ProviderEvent
  | { type: 'fail'; error: ProviderError }
  /** Blocks until the call's signal aborts, like an upstream that stopped sending. */
  | { type: 'hang' };

export interface ScriptedAdapter extends ProviderAdapter {
  /** Every call received, in order, when recording is on: tests assert on what was sent. */
  readonly calls: ModelCall[];
}

/**
 * Adapter whose behaviour is a script: `script(call, n)` returns the steps of the n-th call.
 * Used by the unit tests and by the demo catalog (no API key needed). Recording keeps every call,
 * whole history included, for the life of the adapter: tests only, never in a running server.
 */
export function createScriptedAdapter(
  provider: string,
  script: (call: ModelCall, callIndex: number) => FakeStep[],
  options: { record?: boolean } = {},
): ScriptedAdapter {
  const record = options.record ?? true;
  const calls: ModelCall[] = [];
  let count = 0;
  return {
    provider,
    calls,
    async *stream(call: ModelCall, signal: AbortSignal) {
      const steps = script(call, count++);
      if (record) calls.push(call);
      for (const step of steps) {
        // Yield to the event loop between events, as a network stream would.
        await new Promise((resolve) => setImmediate(resolve));
        if (signal.aborted) throw new ProviderError(provider, 'aborted', 'aborted');
        if (step.type === 'fail') throw step.error;
        if (step.type === 'hang') {
          await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
          throw new ProviderError(provider, 'aborted', 'aborted');
        }
        yield step;
      }
    },
  };
}

/** Text streamed word by word, then the finish and usage events a real provider would send. */
export function textReply(text: string, inputTokens = 10): FakeStep[] {
  const words = text.match(/\S+\s*/g) ?? [];
  return [
    ...words.map((word): FakeStep => ({ type: 'text', text: word })),
    { type: 'finish', reason: 'stop' },
    {
      type: 'usage',
      usage: {
        inputTokens,
        cachedInputTokens: 0,
        cacheWriteInputTokens: 0,
        outputTokens: words.length,
        reasoningTokens: 0,
        estimated: false,
      },
    },
  ];
}

/** A turn that only calls one tool. */
export function toolCallReply(id: string, name: string, args: Record<string, unknown>): FakeStep[] {
  return [
    { type: 'tool_call_delta', index: 0, id, name },
    { type: 'tool_call_delta', index: 0, argumentsDelta: JSON.stringify(args) },
    { type: 'finish', reason: 'tool_calls' },
    {
      type: 'usage',
      usage: {
        inputTokens: 10,
        cachedInputTokens: 0,
        cacheWriteInputTokens: 0,
        outputTokens: 5,
        reasoningTokens: 0,
        estimated: false,
      },
    },
  ];
}

/**
 * Demo behaviour: a message starting with "search:" makes the model call `web_search` once, then
 * answer from the results; anything else is echoed back.
 */
export function createDemoAdapter(provider: string): ScriptedAdapter {
  return createScriptedAdapter(
    provider,
    (call) => {
      const last = call.messages.at(-1);
      if (last?.role === 'tool') return textReply(`Here is what I found:\n${last.content}`);
      const text = last?.role === 'user' ? last.content : '';
      const query = /^search:\s*(.+)$/is.exec(text)?.[1];
      if (query && call.tools.some((tool) => tool.name === 'web_search')) {
        return toolCallReply('demo-call-1', 'web_search', { query });
      }
      return textReply(`You said: ${text}`);
    },
    { record: false },
  );
}
