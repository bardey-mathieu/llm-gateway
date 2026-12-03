import type { ChatMessage } from '../domain/messages.js';
import { type Usage, ZERO_USAGE, addUsage, costMicroUsd, estimateUsage } from '../domain/usage.js';
import type { ModelDefinition } from '../registry/registry.js';

/**
 * Usage of one model call, whatever way it ended. Providers bill a call as soon as it starts
 * generating, so an interrupted call still costs something. A completed call uses the provider's
 * figures. An interrupted one keeps the reported input count (final from the first figure on) and
 * takes the larger of the reported and estimated output, flagged estimated: a running total can
 * lag far behind what was streamed (Anthropic only reports output tokens at the end of the
 * message, so an interrupted stream still shows the 1 token of `message_start`).
 *
 * A call that failed before its first event is free when the provider rejected it (providers do
 * not bill rejected requests). When the gateway abandoned it instead (cancel, deadline, first-event
 * watchdog), the model may have been thinking without streaming: its input is counted, estimated.
 */
export class CallUsage {
  private reported: Usage | undefined;
  private output = '';
  private opened = false;
  private completed = false;
  private abandoned = false;

  constructor(
    readonly model: ModelDefinition,
    private readonly input: readonly ChatMessage[],
  ) {}

  /** Any event received from the provider: from now on the call is billable. */
  markOpened(): void {
    this.opened = true;
  }

  addOutput(text: string): void {
    this.output += text;
  }

  /** Providers send running totals (or a single final figure): the latest one wins. */
  report(usage: Usage): void {
    this.reported = usage;
  }

  /** The gateway aborted the call itself (it may already be running upstream). */
  markAbandoned(): void {
    this.abandoned = true;
  }

  markCompleted(): void {
    this.completed = true;
  }

  usage(): Usage {
    if (this.completed && this.reported) return this.reported;
    const estimate = estimateUsage(this.input, this.output);
    if (!this.opened) return this.abandoned ? { ...estimate, outputTokens: 0 } : ZERO_USAGE;
    if (!this.reported) return estimate;
    return {
      // Reported input counts are final from the first figure on; only output keeps growing.
      inputTokens: this.reported.inputTokens,
      cachedInputTokens: this.reported.cachedInputTokens,
      cacheWriteInputTokens: this.reported.cacheWriteInputTokens,
      outputTokens: Math.max(this.reported.outputTokens, estimate.outputTokens),
      reasoningTokens: this.reported.reasoningTokens,
      estimated: true,
    };
  }
}

/** All calls of one request, including retries and failovers. */
export class UsageLedger {
  private readonly calls: CallUsage[] = [];

  begin(model: ModelDefinition, input: readonly ChatMessage[]): CallUsage {
    const call = new CallUsage(model, input);
    this.calls.push(call);
    return call;
  }

  total(): Usage {
    return this.calls.reduce((sum, call) => addUsage(sum, call.usage()), ZERO_USAGE);
  }

  /** Each call is priced with its own model: a failover can mix providers in one request. */
  costMicroUsd(): number {
    return this.calls.reduce((sum, call) => sum + costMicroUsd(call.usage(), call.model.pricing), 0);
  }
}
