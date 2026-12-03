import { type ErrorKind, ProviderError } from '../domain/errors.js';

/**
 * Shape shared by the three official SDKs' API errors (all generated from the same toolchain or
 * close to it). Read structurally so the classifier does not depend on SDK class identity, which
 * breaks when two copies of an SDK end up in the dependency tree.
 */
interface ApiErrorLike {
  status?: unknown;
  code?: unknown;
  type?: unknown;
  headers?: unknown;
  requestID?: unknown;
}

const NETWORK_CODES = new Set(['ECONNRESET', 'ECONNREFUSED', 'ENOTFOUND', 'EPIPE', 'ETIMEDOUT', 'EAI_AGAIN']);

/** Provider-specific refinement, checked before the generic status mapping. */
export type KindRefiner = (error: unknown, fields: ApiErrorLike) => ErrorKind | undefined;

/**
 * Turns anything an SDK throws into a ProviderError. Decisions use status codes, error type fields
 * and error classes, never the message text: messages change without notice, and a message
 * that merely contains "503" or "512" must not be read as a server error.
 */
export function classifyError(
  provider: string,
  error: unknown,
  signal: AbortSignal,
  refine?: KindRefiner,
): ProviderError {
  if (error instanceof ProviderError) return error;
  const message = error instanceof Error ? error.message : String(error);
  const fields = (typeof error === 'object' && error !== null ? error : {}) as ApiErrorLike;
  const status = typeof fields.status === 'number' ? fields.status : undefined;
  const options = {
    ...(status !== undefined && { status }),
    ...(typeof fields.requestID === 'string' && { upstreamRequestId: fields.requestID }),
    ...retryAfter(fields.headers),
    cause: error,
  };

  // The request's own signal is the only reliable source for "we aborted": SDKs wrap the abort in
  // different error classes, and some report it as a connection error.
  if (signal.aborted) return new ProviderError(provider, 'aborted', message, options);

  const kind = refine?.(error, fields) ?? kindFromStatus(status) ?? kindFromTransport(error);
  return new ProviderError(provider, kind, message, options);
}

function kindFromStatus(status: number | undefined): ErrorKind | undefined {
  if (status === undefined) return undefined;
  if (status === 401 || status === 403) return 'auth';
  if (status === 402) return 'quota_exhausted';
  if (status === 408) return 'timeout';
  if (status === 429) return 'rate_limit';
  if (status === 503 || status === 529) return 'overloaded';
  if (status >= 500) return 'server';
  if (status === 404) return 'model_unavailable';
  if (status >= 400) return 'invalid_request';
  return 'unknown';
}

function kindFromTransport(error: unknown): ErrorKind {
  if (!(error instanceof Error)) return 'unknown';
  // AbortSignal.timeout() and fetch raise a DOMException named TimeoutError.
  if (error.name === 'TimeoutError') return 'timeout';
  const code = (error as { code?: unknown }).code ?? (error.cause as { code?: unknown } | undefined)?.code;
  if (typeof code === 'string' && (NETWORK_CODES.has(code) || code.startsWith('UND_ERR_'))) return 'network';
  return 'unknown';
}

/** Retry-After in seconds (the only form the providers send), when present and sane. */
function retryAfter(headers: unknown): { retryAfterMs?: number } {
  const value = headers instanceof Headers ? headers.get('retry-after') : undefined;
  if (!value) return {};
  const seconds = Number(value);
  return Number.isFinite(seconds) && seconds >= 0 ? { retryAfterMs: Math.round(seconds * 1000) } : {};
}

/**
 * Wraps an adapter's event stream so that any failure, at open or mid-stream, surfaces as a
 * classified ProviderError.
 */
export async function* guardStream<T>(
  provider: string,
  signal: AbortSignal,
  source: () => AsyncIterable<T> | Promise<AsyncIterable<T>>,
  refine?: KindRefiner,
): AsyncGenerator<T> {
  try {
    yield* await source();
  } catch (error) {
    throw classifyError(provider, error, signal, refine);
  }
}
