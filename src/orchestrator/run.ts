import type { Clock } from '../clock.js';
import { KIND_POLICY, type PublicError, ProviderError, abortCauseOf, toPublicError } from '../domain/errors.js';
import type { FinishReason, GatewayEvent } from '../domain/events.js';
import { type ChatMessage, type ToolCall, localToolCallId } from '../domain/messages.js';
import type { Usage } from '../domain/usage.js';
import type { Logger } from '../logger.js';
import { classifyError } from '../providers/classify.js';
import { parseToolArguments } from '../providers/tool-arguments.js';
import type { ModelCall, ProviderAdapter } from '../providers/types.js';
import type { ModelDefinition } from '../registry/registry.js';
import { CitationRegistry } from '../tools/citations.js';
import type { ToolRegistry } from '../tools/registry.js';
import { ToolInputError, type ToolResult } from '../tools/types.js';
import { UsageLedger } from './usage-ledger.js';

export interface RunPolicy {
  /** Tool rounds allowed after the first answer; the next tool request ends with `tool_limit`. */
  maxToolTurns: number;
  /** Attempts on one model before moving to the next one of the chain (1 = no retry). */
  maxAttemptsPerModel: number;
  backoffBaseMs: number;
  /** Longest wait before a retry. A provider asking for more (Retry-After) is skipped instead. */
  backoffMaxMs: number;
  /**
   * An attempt that sends nothing for this long is abandoned and counts as a timeout. Models that
   * think silently before their first token can raise it in the catalog (`firstEventTimeoutMs`).
   */
  firstEventTimeoutMs: number;
  toolTimeoutMs: number;
}

export interface RunDeps {
  /** Adapters by provider name, as named in the catalog. */
  adapters: ReadonlyMap<string, ProviderAdapter>;
  tools: ToolRegistry;
  clock: Clock;
  policy: RunPolicy;
  logger: Logger;
  /** Jitter source, injectable for deterministic tests. */
  random?: () => number;
}

export interface RunInput {
  /** Requested model first, then its fallbacks. Never empty. */
  chain: readonly ModelDefinition[];
  messages: readonly ChatMessage[];
  useTools: boolean;
  /** Client cap; the model's own limit applies when lower. */
  maxOutputTokens?: number | undefined;
  signal: AbortSignal;
}

export interface RunOutcome {
  status: 'completed' | 'failed' | 'cancelled';
  /** Model that answered, or the last one tried when none did. */
  model: string;
  usage: Usage;
  costMicroUsd: number;
  finishReason?: FinishReason | 'tool_limit';
  error?: PublicError;
  /** The underlying failure, for logs only. */
  cause?: unknown;
}

/** A failed model call, and whether any of its output already reached the client. */
class CallFailure extends Error {
  constructor(
    readonly error: ProviderError,
    readonly emitted: boolean,
  ) {
    super(error.message, { cause: error });
  }
}

interface TurnResult {
  text: string;
  toolCalls: ToolCall[];
  finish: FinishReason;
  continuation: unknown;
}

/**
 * Runs one chat request: model calls, server-side tool rounds, retries and failover. Yields the
 * client-facing events (from `fallback` to the terminal `done`/`error`; `meta` is the HTTP
 * layer's) and calls `onSettled` exactly once with the outcome, even when the consumer stops
 * iterating early because the client went away.
 *
 * Failover rule: a failed call is retried, or replaced by the next model of the chain, only while
 * nothing it produced has reached the client. After the first visible token, a failure ends the
 * stream: replaying the answer from another model would show the client two different starts.
 */
export async function* runChat(
  input: RunInput,
  deps: RunDeps,
  onSettled: (outcome: RunOutcome) => void,
): AsyncGenerator<GatewayEvent, void, undefined> {
  const { policy } = deps;
  const random = deps.random ?? Math.random;
  const ledger = new UsageLedger();
  const citations = new CitationRegistry();
  const history: ChatMessage[] = [...input.messages];
  const toolSpecs = input.useTools ? deps.tools.specs() : [];
  /** Set once a call completed or showed output: the rest of the request stays on that model. */
  let model: ModelDefinition | undefined;
  const first = input.chain[0];
  if (!first) throw new Error('empty model chain');
  let lastTried: ModelDefinition = first;
  /** Whether text was already sent, and how it ended: to separate text before and after a tool. */
  let textSent = false;
  let textEndsWithSpace = true;
  let outcome: RunOutcome | undefined;

  const summarize = (status: RunOutcome['status'], extra: Partial<RunOutcome> = {}): RunOutcome => ({
    status,
    model: (model ?? lastTried).id,
    usage: ledger.total(),
    costMicroUsd: ledger.costMicroUsd(),
    ...extra,
  });
  const usageEvent = (o: RunOutcome): GatewayEvent => ({
    type: 'usage',
    model: o.model,
    usage: o.usage,
    costMicroUsd: o.costMicroUsd,
  });

  function retryDelay(error: ProviderError, attempt: number): number | undefined {
    if (!KIND_POLICY[error.kind].retrySameModel || attempt + 1 >= policy.maxAttemptsPerModel) return undefined;
    if (error.retryAfterMs !== undefined) {
      return error.retryAfterMs <= policy.backoffMaxMs ? error.retryAfterMs : undefined;
    }
    const exponential = Math.min(policy.backoffMaxMs, policy.backoffBaseMs * 2 ** attempt);
    // Jitter spreads the retries of requests that failed together, instead of synchronizing them.
    return Math.round(exponential * (0.5 + random() * 0.5));
  }

  async function* attemptCall(candidate: ModelDefinition, turn: number): AsyncGenerator<GatewayEvent, TurnResult> {
    lastTried = candidate;
    const adapter = deps.adapters.get(candidate.provider);
    if (!adapter) throw new Error(`no adapter for provider ${candidate.provider}`);
    // A snapshot, never `history` itself: the tool loop keeps appending to it, and both the usage
    // ledger (evaluated when the request settles) and the adapter must see what this call sent.
    // Continuation state is provider-specific: drop it when this model must not receive it.
    const messages = candidate.replayContinuation ? [...history] : history.map(withoutContinuation);
    const call: ModelCall = {
      providerModel: candidate.providerModel,
      messages,
      tools: candidate.tools ? toolSpecs : [],
      maxOutputTokens: Math.min(candidate.maxOutputTokens, input.maxOutputTokens ?? Number.POSITIVE_INFINITY),
      extraParams: candidate.extraParams,
    };
    const usage = ledger.begin(candidate, messages);
    const watchdog = new AbortController();
    const signal = AbortSignal.any([input.signal, watchdog.signal]);
    const firstEventTimeoutMs = candidate.firstEventTimeoutMs ?? policy.firstEventTimeoutMs;
    const timer = setTimeout(() => watchdog.abort(), firstEventTimeoutMs);
    const timedOut = () => watchdog.signal.aborted && !input.signal.aborted;

    let emitted = false;
    let firstTextOfCall = true;
    let text = '';
    let finish: FinishReason | undefined;
    let continuation: unknown;
    const partialCalls = new Map<number, { id?: string; name?: string; args: string }>();

    try {
      for await (const event of adapter.stream(call, signal)) {
        clearTimeout(timer);
        usage.markOpened();
        switch (event.type) {
          case 'text': {
            text += event.text;
            usage.addOutput(event.text);
            let out = event.text;
            if (firstTextOfCall && textSent && !textEndsWithSpace && !/^\s/.test(out)) out = `\n\n${out}`;
            firstTextOfCall = false;
            textSent = true;
            textEndsWithSpace = /\s$/.test(out);
            emitted = true;
            model ??= candidate;
            yield { type: 'text_delta', text: out };
            break;
          }
          case 'reasoning':
            usage.addOutput(event.text);
            emitted = true;
            model ??= candidate;
            yield { type: 'reasoning_delta', text: event.text };
            break;
          case 'tool_call_delta': {
            const partial = partialCalls.get(event.index) ?? { args: '' };
            if (event.id) partial.id = event.id;
            if (event.name) partial.name = event.name;
            if (event.argumentsDelta) {
              partial.args += event.argumentsDelta;
              usage.addOutput(event.argumentsDelta);
            }
            partialCalls.set(event.index, partial);
            break;
          }
          case 'finish':
            finish = event.reason;
            break;
          case 'usage':
            usage.report(event.usage);
            break;
          case 'continuation':
            continuation = event.state;
            break;
        }
      }
    } catch (error) {
      if (signal.aborted) usage.markAbandoned();
      let failure = error instanceof ProviderError ? error : classifyError(adapter.provider, error, signal);
      if (timedOut())
        failure = new ProviderError(adapter.provider, 'timeout', `no event within ${firstEventTimeoutMs} ms`);
      throw new CallFailure(failure, emitted);
    } finally {
      clearTimeout(timer);
    }

    // A stream that closes without a finish reason was cut, not completed. Some SDKs end their
    // iterator quietly when aborted, so the watchdog is checked here too.
    if (finish === undefined) {
      if (signal.aborted) usage.markAbandoned();
      const failure = timedOut()
        ? new ProviderError(adapter.provider, 'timeout', `no event within ${firstEventTimeoutMs} ms`)
        : new ProviderError(adapter.provider, 'network', 'stream ended without finish reason');
      throw new CallFailure(failure, emitted);
    }
    usage.markCompleted();
    model = candidate;
    const toolCalls = [...partialCalls.entries()]
      .sort(([a], [b]) => a - b)
      .map(([index, partial]) => ({
        id: partial.id ?? localToolCallId(turn, index),
        name: partial.name ?? '',
        arguments: partial.args,
      }));
    return { text, toolCalls, finish, continuation };
  }

  async function* callWithPolicy(turn: number): AsyncGenerator<GatewayEvent, TurnResult> {
    const candidates = model ? [model] : input.chain;
    let lastError: ProviderError | undefined;
    for (const [position, candidate] of candidates.entries()) {
      if (position > 0 && lastError) {
        yield { type: 'fallback', from: candidates[position - 1]?.id ?? '', to: candidate.id, reason: lastError.kind };
      }
      for (let attempt = 0; ; attempt++) {
        try {
          return yield* attemptCall(candidate, turn);
        } catch (error) {
          if (!(error instanceof CallFailure) || error.emitted || input.signal.aborted) throw error;
          lastError = error.error;
          deps.logger.warn(
            { provider: lastError.provider, model: candidate.id, kind: lastError.kind, attempt, err: lastError },
            'model call failed',
          );
          const delay = retryDelay(lastError, attempt);
          if (delay === undefined) break;
          await deps.clock.sleep(delay, input.signal);
        }
      }
      if (!KIND_POLICY[lastError.kind].tryNextModel) break;
    }
    if (!lastError) throw new Error('unreachable: no attempt was made');
    throw new CallFailure(lastError, false);
  }

  async function executeTool(call: ToolCall): Promise<ToolResult & { ok: boolean }> {
    const tool = deps.tools.get(call.name);
    if (!tool) return { ok: false, content: `Unknown tool "${call.name}".`, citations: [] };
    const args = parseToolArguments(call.arguments);
    if (!args) return { ok: false, content: 'Invalid arguments: expected a JSON object.', citations: [] };
    const signal = AbortSignal.any([input.signal, AbortSignal.timeout(policy.toolTimeoutMs)]);
    try {
      return { ok: true, ...(await tool.execute(args, { signal, citations })) };
    } catch (error) {
      if (input.signal.aborted) throw error;
      if (error instanceof ToolInputError)
        return { ok: false, content: `Invalid arguments: ${error.message}`, citations: [] };
      // The model only learns that the tool failed; details stay in the logs.
      deps.logger.warn({ tool: call.name, err: error }, 'tool failed');
      return { ok: false, content: 'The tool failed. Answer without it.', citations: [] };
    }
  }

  try {
    let finishReason: FinishReason | 'tool_limit';
    try {
      for (let turn = 0; ; turn++) {
        const result = yield* callWithPolicy(turn);
        const calls = toolSpecs.length > 0 && result.finish === 'tool_calls' ? result.toolCalls : [];
        if (calls.length === 0) {
          finishReason = result.finish === 'tool_calls' ? 'stop' : result.finish;
          break;
        }
        if (turn >= policy.maxToolTurns) {
          finishReason = 'tool_limit';
          break;
        }
        history.push({
          role: 'assistant',
          content: result.text,
          toolCalls: calls,
          ...(result.continuation !== undefined && { continuation: result.continuation }),
        });
        // Sequential on purpose: tool events stay in order and the load on tool backends stays bounded.
        for (const call of calls) {
          yield { type: 'tool_started', callId: call.id, name: call.name };
          const toolResult = await executeTool(call);
          history.push({ role: 'tool', toolCallId: call.id, name: call.name, content: toolResult.content });
          yield {
            type: 'tool_finished',
            callId: call.id,
            name: call.name,
            ok: toolResult.ok,
            citations: toolResult.citations,
          };
        }
      }
    } catch (error) {
      const failure = error instanceof CallFailure ? error.error : error;
      const status = abortCauseOf(input.signal) ? 'cancelled' : 'failed';
      outcome = summarize(status, { error: toPublicError(failure, input.signal), cause: failure });
      yield usageEvent(outcome);
      yield { type: 'error', code: outcome.error?.code ?? 'internal_error', message: outcome.error?.message ?? '' };
      return;
    }
    outcome = summarize('completed', { finishReason });
    yield usageEvent(outcome);
    yield { type: 'done', finishReason };
  } finally {
    // Reached even when the consumer stopped iterating (client gone): usage is still recorded.
    onSettled(outcome ?? summarize('cancelled'));
  }
}

function withoutContinuation(message: ChatMessage): ChatMessage {
  if (message.role !== 'assistant' || message.continuation === undefined) return message;
  const { continuation: _continuation, ...rest } = message;
  return rest;
}
