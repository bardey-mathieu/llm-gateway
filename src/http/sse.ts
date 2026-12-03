import { once } from 'node:events';
import type { ServerResponse } from 'node:http';
import type { GatewayEvent } from '../domain/events.js';

/**
 * Server-sent events writer that enforces the contract's framing:
 * - exactly one terminal event (`done` or `error`), after which nothing is written;
 * - a comment line every `heartbeatMs`, so proxies and load balancers do not close a connection
 *   that stays silent while a tool runs or a model thinks;
 * - backpressure: when the client reads slower than the model writes, `send` waits for `drain`
 *   instead of buffering the whole answer in memory.
 */
export class SseWriter {
  private ended = false;
  private readonly heartbeat: NodeJS.Timeout;

  constructor(
    private readonly res: ServerResponse,
    /** Aborts when the client goes away: a pending `drain` wait must not hang forever. */
    private readonly signal: AbortSignal,
    heartbeatMs: number,
    headers: Record<string, string> = {},
  ) {
    res.writeHead(200, {
      'content-type': 'text/event-stream; charset=utf-8',
      'cache-control': 'no-cache, no-transform',
      connection: 'keep-alive',
      // Disables response buffering in nginx-style reverse proxies.
      'x-accel-buffering': 'no',
      ...headers,
    });
    this.heartbeat = setInterval(() => {
      if (this.writable() && !res.writableNeedDrain) res.write(': keep-alive\n\n');
    }, heartbeatMs);
    this.heartbeat.unref();
  }

  async send(event: GatewayEvent): Promise<void> {
    if (!this.writable()) return;
    const flushed = this.res.write(`event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`);
    if (event.type === 'done' || event.type === 'error') {
      this.end();
      return;
    }
    if (!flushed) {
      try {
        await once(this.res, 'drain', { signal: this.signal });
      } catch {
        // Client gone: the request signal has fired and the run is winding down.
      }
    }
  }

  end(): void {
    if (this.ended) return;
    this.ended = true;
    clearInterval(this.heartbeat);
    if (!this.res.writableEnded) this.res.end();
  }

  private writable(): boolean {
    if (this.ended || this.res.destroyed || this.res.writableEnded) {
      clearInterval(this.heartbeat);
      return false;
    }
    return true;
  }
}
