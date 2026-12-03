import type { Clock } from '../clock.js';

export type RateDecision = { allowed: true } | { allowed: false; retryAfterMs: number };

/** Port: the in-memory implementation is per instance; a shared store (Redis...) goes behind it. */
export interface RateLimiter {
  take(key: string): RateDecision;
}

/**
 * Sliding-window log: at most `limit` requests in any `windowMs` interval, with no burst at window
 * boundaries (a fixed window lets 2 × limit through around the boundary). Memory is one timestamp
 * per accepted request in the window, per key; keys are API key ids, a small bounded set.
 */
export class SlidingWindowRateLimiter implements RateLimiter {
  private readonly hits = new Map<string, number[]>();

  constructor(
    private readonly limit: number,
    private readonly windowMs: number,
    private readonly clock: Clock,
  ) {}

  take(key: string): RateDecision {
    const now = this.clock.now();
    const recent = (this.hits.get(key) ?? []).filter((at) => at > now - this.windowMs);
    const oldest = recent[0];
    if (recent.length >= this.limit && oldest !== undefined) {
      this.hits.set(key, recent);
      return { allowed: false, retryAfterMs: oldest + this.windowMs - now };
    }
    recent.push(now);
    this.hits.set(key, recent);
    return { allowed: true };
  }
}
