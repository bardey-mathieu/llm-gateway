import { RequestAborted } from '../domain/errors.js';

export interface CancelMessage {
  requestId: string;
  /** Only the key that started a request may cancel it. */
  keyId: string;
}

/**
 * Transport for cancellation requests. Behind a load balancer, `POST .../cancel` often lands on an
 * instance that is not running the stream; a shared bus (Redis pub/sub, Postgres LISTEN/NOTIFY,
 * a cloud pub/sub topic) carries the message to the one that is. The in-memory bus below only
 * covers a single instance.
 */
export interface CancelBus {
  publish(message: CancelMessage): Promise<void>;
  subscribe(handler: (message: CancelMessage) => void): () => void;
}

export class InMemoryCancelBus implements CancelBus {
  private readonly handlers = new Set<(message: CancelMessage) => void>();

  async publish(message: CancelMessage): Promise<void> {
    for (const handler of this.handlers) handler(message);
  }

  subscribe(handler: (message: CancelMessage) => void): () => void {
    this.handlers.add(handler);
    return () => this.handlers.delete(handler);
  }
}

/**
 * Requests running on this instance, by request id. A request registers before its first
 * provider call, so a cancel that arrives while the request is still being prepared is not lost.
 */
export class CancelRegistry {
  private readonly running = new Map<string, { keyId: string; controller: AbortController }>();
  private readonly unsubscribe: () => void;

  constructor(bus: CancelBus) {
    this.unsubscribe = bus.subscribe((message) => this.handle(message));
  }

  register(requestId: string, keyId: string, controller: AbortController): () => void {
    this.running.set(requestId, { keyId, controller });
    return () => this.running.delete(requestId);
  }

  /** Aborts every request running on this instance (shutdown). Each one still settles its usage. */
  abortAll(reason: RequestAborted): void {
    for (const { controller } of this.running.values()) controller.abort(reason);
  }

  get size(): number {
    return this.running.size;
  }

  close(): void {
    this.unsubscribe();
  }

  private handle(message: CancelMessage): void {
    const entry = this.running.get(message.requestId);
    if (entry && entry.keyId === message.keyId) entry.controller.abort(new RequestAborted('cancelled'));
  }
}
