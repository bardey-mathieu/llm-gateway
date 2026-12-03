import type { FastifyInstance } from 'fastify';
import { RequestAborted } from '../domain/errors.js';
import type { CancelRegistry } from './cancel.js';

/**
 * Graceful stop. New connections are refused at once; running requests get `graceMs` to finish.
 * After that they are aborted: each run then sends its terminal `error` event (`shutting_down`),
 * records its usage in its `finally` and ends its response, which lets the server close.
 *
 * Without the abort, `app.close()` would wait for long streams, and the platform would kill the
 * process first (Cloud Run allows about 10 s after SIGTERM): those requests would vanish without
 * a usage record.
 */
export async function shutdown(app: FastifyInstance, cancelRegistry: CancelRegistry, graceMs: number): Promise<void> {
  const closed = app.close();
  const timer = setTimeout(() => {
    app.log.warn({ running: cancelRegistry.size }, 'grace period over: aborting running requests');
    cancelRegistry.abortAll(new RequestAborted('shutdown'));
  }, graceMs);
  try {
    await closed;
  } finally {
    clearTimeout(timer);
    cancelRegistry.close();
  }
}
