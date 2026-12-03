import { EventEmitter } from 'node:events';
import type { ServerResponse } from 'node:http';
import { describe, expect, it, vi } from 'vitest';
import { ApiKeyAuth, sha256 } from '../src/http/auth.js';
import { CancelRegistry, InMemoryCancelBus } from '../src/http/cancel.js';
import { SlidingWindowRateLimiter } from '../src/http/rate-limit.js';
import { SseWriter } from '../src/http/sse.js';
import { RequestAborted } from '../src/domain/errors.js';
import { fakeClock } from './helpers.js';

/** Just enough of ServerResponse for SseWriter, with a switch to simulate a slow reader. */
class FakeResponse extends EventEmitter {
  chunks: string[] = [];
  headers: Record<string, string> = {};
  destroyed = false;
  writableEnded = false;
  writableNeedDrain = false;
  slow = false;
  writeHead(_status: number, headers: Record<string, string>) {
    this.headers = headers;
    return this;
  }
  write(chunk: string) {
    this.chunks.push(chunk);
    this.writableNeedDrain = this.slow;
    return !this.slow;
  }
  end() {
    this.writableEnded = true;
  }
  asResponse() {
    return this as unknown as ServerResponse;
  }
}

describe('SseWriter', () => {
  it('frames events, sets streaming headers and stops after the terminal event', async () => {
    const res = new FakeResponse();
    const sse = new SseWriter(res.asResponse(), new AbortController().signal, 60_000, { 'x-request-id': 'r1' });
    await sse.send({ type: 'text_delta', text: 'hi' });
    await sse.send({ type: 'done', finishReason: 'stop' });
    await sse.send({ type: 'text_delta', text: 'too late' });
    expect(res.headers).toMatchObject({ 'content-type': 'text/event-stream; charset=utf-8', 'x-request-id': 'r1' });
    expect(res.chunks).toEqual([
      'event: text_delta\ndata: {"type":"text_delta","text":"hi"}\n\n',
      'event: done\ndata: {"type":"done","finishReason":"stop"}\n\n',
    ]);
    expect(res.writableEnded).toBe(true);
  });

  it('sends heartbeats while idle', () => {
    vi.useFakeTimers();
    try {
      const res = new FakeResponse();
      const sse = new SseWriter(res.asResponse(), new AbortController().signal, 1000);
      vi.advanceTimersByTime(2500);
      expect(res.chunks).toEqual([': keep-alive\n\n', ': keep-alive\n\n']);
      sse.end();
      vi.advanceTimersByTime(5000);
      expect(res.chunks).toHaveLength(2);
    } finally {
      vi.useRealTimers();
    }
  });

  it('waits for drain under backpressure, and gives up when the client leaves', async () => {
    const res = new FakeResponse();
    res.slow = true;
    const controller = new AbortController();
    const sse = new SseWriter(res.asResponse(), controller.signal, 60_000);
    let resolved = false;
    const pending = sse.send({ type: 'text_delta', text: 'a' }).then(() => (resolved = true));
    await new Promise((r) => setImmediate(r));
    expect(resolved).toBe(false);
    res.emit('drain');
    await pending;

    const stuck = sse.send({ type: 'text_delta', text: 'b' });
    controller.abort();
    await expect(stuck).resolves.toBeUndefined();
  });

  it('writes nothing to a destroyed response', async () => {
    const res = new FakeResponse();
    const sse = new SseWriter(res.asResponse(), new AbortController().signal, 60_000);
    res.destroyed = true;
    await sse.send({ type: 'text_delta', text: 'x' });
    expect(res.chunks).toEqual([]);
  });
});

describe('ApiKeyAuth', () => {
  const auth = new ApiKeyAuth([
    { id: 'team-a', sha256: sha256('key-a-secret').toString('hex') },
    { id: 'team-b', sha256: sha256('key-b-secret').toString('hex') },
  ]);

  it('returns the key id for a valid bearer token', () => {
    expect(auth.authenticate('Bearer key-b-secret')).toBe('team-b');
  });

  it.each([
    undefined,
    '',
    'key-a-secret',
    'Bearer ',
    'Bearer key-a-secre',
    'Basic key-a-secret',
    'Bearer key-a-secret extra',
  ])('rejects %j', (header) => {
    expect(auth.authenticate(header)).toBeUndefined();
  });
});

describe('SlidingWindowRateLimiter', () => {
  it('allows `limit` requests in any window, per key, and says when to retry', () => {
    const time = fakeClock(0);
    const limiter = new SlidingWindowRateLimiter(2, 1000, time.clock);
    expect(limiter.take('k').allowed).toBe(true);
    time.advance(600);
    expect(limiter.take('k').allowed).toBe(true);
    expect(limiter.take('k')).toEqual({ allowed: false, retryAfterMs: 400 });
    expect(limiter.take('other').allowed).toBe(true);
    time.advance(400); // the first hit leaves the window
    expect(limiter.take('k').allowed).toBe(true);
    // No burst at a window boundary: the hit at 600 and the one at 1000 are still in the window.
    expect(limiter.take('k').allowed).toBe(false);
  });
});

describe('cancellation', () => {
  it('aborts a running request only for the key that started it', async () => {
    const bus = new InMemoryCancelBus();
    const registry = new CancelRegistry(bus);
    const controller = new AbortController();
    const unregister = registry.register('req-1', 'team-a', controller);

    await bus.publish({ requestId: 'req-1', keyId: 'team-b' });
    expect(controller.signal.aborted).toBe(false);
    await bus.publish({ requestId: 'req-2', keyId: 'team-a' });
    expect(controller.signal.aborted).toBe(false);
    await bus.publish({ requestId: 'req-1', keyId: 'team-a' });
    expect(controller.signal.aborted).toBe(true);
    expect(controller.signal.reason).toMatchObject({ abortCause: 'cancelled' });

    unregister();
    registry.close();
  });

  it('ignores requests that already finished', async () => {
    const bus = new InMemoryCancelBus();
    const registry = new CancelRegistry(bus);
    const controller = new AbortController();
    registry.register('req-1', 'team-a', controller)();
    await bus.publish({ requestId: 'req-1', keyId: 'team-a' });
    expect(controller.signal.aborted).toBe(false);
  });
});

describe('auth scheme case and shutdown abort', () => {
  it('accepts the Bearer scheme in any case, but not a different key case', () => {
    const auth = new ApiKeyAuth([{ id: 'a', sha256: sha256('Key-1').toString('hex') }]);
    expect(auth.authenticate('bearer Key-1')).toBe('a');
    expect(auth.authenticate('BEARER Key-1')).toBe('a');
    expect(auth.authenticate('Bearer key-1')).toBeUndefined();
  });

  it('aborts every running request with the shutdown cause', () => {
    const registry = new CancelRegistry(new InMemoryCancelBus());
    const first = new AbortController();
    const second = new AbortController();
    registry.register('r1', 'a', first);
    registry.register('r2', 'b', second);
    expect(registry.size).toBe(2);
    registry.abortAll(new RequestAborted('shutdown'));
    expect([first.signal.reason, second.signal.reason]).toMatchObject([
      { abortCause: 'shutdown' },
      { abortCause: 'shutdown' },
    ]);
  });
});
