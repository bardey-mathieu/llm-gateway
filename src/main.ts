import { systemClock } from './clock.js';
import { loadConfig } from './config.js';
import { buildApp } from './http/app.js';
import { ApiKeyAuth } from './http/auth.js';
import { CancelRegistry, InMemoryCancelBus } from './http/cancel.js';
import { SlidingWindowRateLimiter } from './http/rate-limit.js';
import { shutdown } from './http/shutdown.js';
import { createAdapters } from './providers/factory.js';
import { loadCatalog } from './registry/catalog.js';
import { ModelRegistry } from './registry/registry.js';
import { ToolRegistry } from './tools/registry.js';
import { createWebSearchTool, fakeSearchBackend } from './tools/web-search.js';

// Composition root: the only module with side effects at startup. Everything is built here and
// injected, so no module holds a singleton created at import time.
const config = loadConfig(process.env);
const catalog = await loadCatalog(config.MODELS_FILE);
const registry = new ModelRegistry(catalog, systemClock);
const cancelBus = new InMemoryCancelBus();
const cancelRegistry = new CancelRegistry(cancelBus);

const app = buildApp({
  registry,
  run: {
    adapters: createAdapters(catalog.providers, config.secret),
    tools: new ToolRegistry([createWebSearchTool(fakeSearchBackend)]),
    clock: systemClock,
    policy: {
      maxToolTurns: config.MAX_TOOL_TURNS,
      maxAttemptsPerModel: config.MAX_ATTEMPTS_PER_MODEL,
      backoffBaseMs: config.BACKOFF_BASE_MS,
      backoffMaxMs: config.BACKOFF_MAX_MS,
      firstEventTimeoutMs: config.FIRST_EVENT_TIMEOUT_MS,
      toolTimeoutMs: config.TOOL_TIMEOUT_MS,
    },
  },
  auth: new ApiKeyAuth(config.API_KEYS),
  rateLimiter: new SlidingWindowRateLimiter(config.RATE_LIMIT_PER_MINUTE, 60_000, systemClock),
  cancelBus,
  cancelRegistry,
  clock: systemClock,
  requestTimeoutMs: config.REQUEST_TIMEOUT_MS,
  sseHeartbeatMs: config.SSE_HEARTBEAT_MS,
  logger: { level: config.LOG_LEVEL },
});

for (const signal of ['SIGTERM', 'SIGINT'] as const) {
  process.once(signal, () => {
    app.log.info({ signal }, 'shutting down');
    shutdown(app, cancelRegistry, config.SHUTDOWN_GRACE_MS).then(
      () => process.exit(0),
      (error: unknown) => {
        app.log.error({ err: error }, 'shutdown failed');
        process.exit(1);
      },
    );
  });
}

await app.listen({ port: config.PORT, host: config.HOST });
