import { randomUUID } from 'node:crypto';
import Fastify, {
  type FastifyInstance,
  type FastifyReply,
  type FastifyRequest,
  type FastifyServerOptions,
} from 'fastify';
import { z } from 'zod';
import type { Clock } from '../clock.js';
import { RequestAborted, publicError } from '../domain/errors.js';
import { type Citation, type GatewayEvent, PROTOCOL_VERSION } from '../domain/events.js';
import { type RunDeps, type RunOutcome, runChat } from '../orchestrator/run.js';
import type { ModelRegistry } from '../registry/registry.js';
import { type UsageSink, createLogUsageSink } from '../usage/sink.js';
import type { ApiKeyAuth } from './auth.js';
import type { CancelBus, CancelRegistry } from './cancel.js';
import type { RateLimiter } from './rate-limit.js';
import { SseWriter } from './sse.js';

declare module 'fastify' {
  interface FastifyRequest {
    /** Id of the API key that authenticated the request (set by the /v1 auth hook). */
    keyId: string;
  }
}

export interface AppDeps {
  registry: ModelRegistry;
  run: Omit<RunDeps, 'logger'>;
  auth: ApiKeyAuth;
  rateLimiter: RateLimiter;
  cancelBus: CancelBus;
  cancelRegistry: CancelRegistry;
  /** Defaults to one structured log line per request. */
  usageSink?: UsageSink;
  clock: Clock;
  requestTimeoutMs: number;
  sseHeartbeatMs: number;
  logger?: FastifyServerOptions['logger'];
}

const messageSchema = z.discriminatedUnion('role', [
  z.object({ role: z.literal('system'), content: z.string().min(1) }),
  z.object({ role: z.literal('user'), content: z.string().min(1) }),
  z.object({ role: z.literal('assistant'), content: z.string().min(1) }),
]);

/** Request body. Tool messages are not accepted: tools run server-side, inside one request. */
const chatBodySchema = z.strictObject({
  model: z.string().min(1).max(200),
  messages: z.array(messageSchema).min(1).max(500),
  stream: z.boolean().default(true),
  /** Lets the model use the gateway's server-side tools. */
  tools: z.boolean().default(true),
  maxOutputTokens: z.int().positive().optional(),
});

function errorBody(code: string, message: string, requestId?: string) {
  return { ...(requestId && { requestId }), error: { code, message } };
}

export function buildApp(deps: AppDeps): FastifyInstance {
  // Body size is capped by Fastify's default bodyLimit (1 MiB), which also bounds prompt size.
  const app = Fastify({ logger: deps.logger ?? false });
  const runDeps: RunDeps = { ...deps.run, logger: app.log };
  const usageSink = deps.usageSink ?? createLogUsageSink(app.log);

  app.setErrorHandler((error: Error & { statusCode?: number }, request, reply) => {
    const status = error.statusCode ?? 500;
    if (status < 500) {
      // Fastify's own client errors (malformed JSON, body too large): their messages are safe.
      return reply.code(status).send(errorBody('invalid_request', error.message));
    }
    request.log.error({ err: error }, 'unhandled error');
    return reply.code(500).send(errorBody('internal_error', 'Internal error.'));
  });

  app.get('/healthz', async () => ({ status: 'ok' }));

  app.register(
    async (v1) => {
      v1.decorateRequest('keyId', '');
      v1.addHook('onRequest', async (request, reply) => {
        const keyId = deps.auth.authenticate(request.headers.authorization);
        if (!keyId) return reply.code(401).send(errorBody('unauthorized', 'Missing or invalid API key.'));
        const decision = deps.rateLimiter.take(keyId);
        if (!decision.allowed) {
          return reply
            .code(429)
            .header('retry-after', String(Math.ceil(decision.retryAfterMs / 1000)))
            .send(errorBody('rate_limited', 'Too many requests.'));
        }
        request.keyId = keyId;
      });

      v1.get('/models', async () => ({ models: deps.registry.publicIds() }));

      v1.post('/chat', (request, reply) => handleChat(request, reply, deps, runDeps, usageSink));

      v1.post<{ Params: { requestId: string } }>('/requests/:requestId/cancel', async (request, reply) => {
        await deps.cancelBus.publish({ requestId: request.params.requestId, keyId: request.keyId });
        // Always 202: whether the id exists (and on which instance) is not revealed to the caller.
        return reply.code(202).send({ status: 'accepted' });
      });
    },
    { prefix: '/v1' },
  );

  return app;
}

async function handleChat(
  request: FastifyRequest,
  reply: FastifyReply,
  deps: AppDeps,
  runDeps: RunDeps,
  usageSink: UsageSink,
) {
  const parsed = chatBodySchema.safeParse(request.body);
  if (!parsed.success) {
    return reply.code(400).send({
      ...errorBody('invalid_body', 'The request body does not match the schema.'),
      issues: parsed.error.issues.map((issue) => ({ path: issue.path.join('.'), message: issue.message })),
    });
  }
  const body = parsed.data;
  const chain = deps.registry.chain(body.model);
  if (chain.length === 0) return reply.code(404).send(errorBody('unknown_model', `Unknown model "${body.model}".`));

  const requestId = randomUUID();
  const startedAt = deps.clock.now();
  const controller = new AbortController();
  const deadline = setTimeout(() => controller.abort(new RequestAborted('deadline')), deps.requestTimeoutMs);
  // `close` also fires after a normal end; only a close before the response finished is a disconnect.
  const onClose = () => {
    if (!reply.raw.writableFinished) controller.abort(new RequestAborted('client_disconnected'));
  };
  reply.raw.on('close', onClose);
  // Registered before any provider call: a cancel sent right after `meta` always finds the request.
  const unregister = deps.cancelRegistry.register(requestId, request.keyId, controller);

  const settle = (outcome: RunOutcome) => {
    usageSink.record({
      requestId,
      keyId: request.keyId,
      model: outcome.model,
      status: outcome.status,
      ...(outcome.finishReason && { finishReason: outcome.finishReason }),
      ...(outcome.error && { errorCode: outcome.error.code }),
      usage: outcome.usage,
      costMicroUsd: outcome.costMicroUsd,
      durationMs: deps.clock.now() - startedAt,
    });
    if (outcome.status === 'failed') request.log.warn({ requestId, err: outcome.cause }, 'chat request failed');
  };
  const events = runChat(
    {
      chain,
      messages: body.messages,
      useTools: body.tools,
      maxOutputTokens: body.maxOutputTokens,
      signal: controller.signal,
    },
    runDeps,
    settle,
  );

  try {
    if (body.stream) {
      reply.hijack();
      const sse = new SseWriter(reply.raw, controller.signal, deps.sseHeartbeatMs, { 'x-request-id': requestId });
      await sse.send({ type: 'meta', requestId, protocol: PROTOCOL_VERSION });
      try {
        for await (const event of events) await sse.send(event);
      } finally {
        // Even if the run throws: an unterminated hijacked response would keep its heartbeat forever.
        sse.end();
      }
      return;
    }
    const result = await collect(events);
    reply.header('x-request-id', requestId);
    if (result.error) {
      return reply.code(result.error.httpStatus).send(errorBody(result.error.code, result.error.message, requestId));
    }
    return reply.send({ requestId, ...result.body });
  } finally {
    clearTimeout(deadline);
    unregister();
    reply.raw.off('close', onClose);
  }
}

/** Non-streaming mode: the same run, aggregated. One code path means one set of guarantees. */
async function collect(events: AsyncIterable<GatewayEvent>) {
  let text = '';
  let reasoning = '';
  const citations = new Map<number, Citation>();
  const tools: Array<{ callId: string; name: string; ok: boolean }> = [];
  const fallbacks: Array<{ from: string; to: string; reason: string }> = [];
  let usage: Extract<GatewayEvent, { type: 'usage' }> | undefined;
  for await (const event of events) {
    switch (event.type) {
      case 'text_delta':
        text += event.text;
        break;
      case 'reasoning_delta':
        reasoning += event.text;
        break;
      case 'tool_finished':
        tools.push({ callId: event.callId, name: event.name, ok: event.ok });
        for (const citation of event.citations) citations.set(citation.n, citation);
        break;
      case 'fallback':
        fallbacks.push({ from: event.from, to: event.to, reason: event.reason });
        break;
      case 'usage':
        usage = event;
        break;
      case 'error':
        return { error: publicError(event.code) };
      case 'done':
        return {
          body: {
            model: usage?.model,
            text,
            ...(reasoning && { reasoning }),
            finishReason: event.finishReason,
            citations: [...citations.values()],
            tools,
            fallbacks,
            usage: usage?.usage,
            costMicroUsd: usage?.costMicroUsd,
          },
        };
    }
  }
  return { error: publicError('internal_error') };
}
