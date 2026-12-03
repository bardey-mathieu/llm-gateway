/**
 * Error model. Adapters turn every SDK failure into a `ProviderError` with a `kind`; everything
 * above them (failover, HTTP layer) only looks at the kind. Provider messages are kept for logs
 * and never sent to clients: they can carry account ids, model names or internal hints.
 */

export const ERROR_KINDS = [
  'rate_limit',
  'overloaded',
  'server',
  'network',
  'timeout',
  'auth',
  'quota_exhausted',
  'model_unavailable',
  'invalid_request',
  'aborted',
  'unknown',
] as const;
export type ErrorKind = (typeof ERROR_KINDS)[number];

interface KindPolicy {
  /** Same model again (after a backoff) may succeed. */
  retrySameModel: boolean;
  /** Another model, usually at another provider, may succeed. */
  tryNextModel: boolean;
}

/**
 * Two separate questions per kind. A provider out of credits (`quota_exhausted`), with a revoked
 * key (`auth`) or that no longer serves the model (`model_unavailable`: a 404, i.e. a retired
 * model or a catalog mistake, never the client's doing) will fail again, but the next model of the
 * chain has another upstream id, often at another provider. An `invalid_request` is not failed
 * over: the same payload is likely invalid everywhere, and retrying it only multiplies cost and
 * latency.
 */
export const KIND_POLICY: Readonly<Record<ErrorKind, KindPolicy>> = {
  rate_limit: { retrySameModel: true, tryNextModel: true },
  overloaded: { retrySameModel: true, tryNextModel: true },
  server: { retrySameModel: true, tryNextModel: true },
  network: { retrySameModel: true, tryNextModel: true },
  timeout: { retrySameModel: true, tryNextModel: true },
  auth: { retrySameModel: false, tryNextModel: true },
  quota_exhausted: { retrySameModel: false, tryNextModel: true },
  model_unavailable: { retrySameModel: false, tryNextModel: true },
  invalid_request: { retrySameModel: false, tryNextModel: false },
  aborted: { retrySameModel: false, tryNextModel: false },
  unknown: { retrySameModel: false, tryNextModel: false },
};

export class ProviderError extends Error {
  override readonly name = 'ProviderError';
  readonly provider: string;
  readonly kind: ErrorKind;
  readonly status: number | undefined;
  /** Upstream request id, for correlating with the provider's support. Logged, never returned. */
  readonly upstreamRequestId: string | undefined;
  /** Delay asked by the provider (Retry-After), when it sent one. */
  readonly retryAfterMs: number | undefined;

  constructor(
    provider: string,
    kind: ErrorKind,
    message: string,
    options: { status?: number; upstreamRequestId?: string; retryAfterMs?: number; cause?: unknown } = {},
  ) {
    super(message, { cause: options.cause });
    this.provider = provider;
    this.kind = kind;
    this.status = options.status;
    this.upstreamRequestId = options.upstreamRequestId;
    this.retryAfterMs = options.retryAfterMs;
  }
}

/** Why a request's AbortSignal fired. Stored as the signal's `reason`. */
export type AbortCause = 'client_disconnected' | 'cancelled' | 'deadline' | 'shutdown';

export class RequestAborted extends Error {
  override readonly name = 'RequestAborted';
  readonly abortCause: AbortCause;
  constructor(abortCause: AbortCause) {
    super(`request aborted: ${abortCause}`);
    this.abortCause = abortCause;
  }
}

export function abortCauseOf(signal: AbortSignal): AbortCause | undefined {
  if (!signal.aborted) return undefined;
  return signal.reason instanceof RequestAborted ? signal.reason.abortCause : 'cancelled';
}

/** What a client sees. Codes are part of the public contract; messages are fixed strings. */
export interface PublicError {
  code: PublicErrorCode;
  message: string;
  httpStatus: number;
}

export type PublicErrorCode =
  | 'upstream_unavailable'
  | 'upstream_misconfigured'
  | 'upstream_rejected'
  | 'cancelled'
  | 'deadline_exceeded'
  | 'shutting_down'
  | 'internal_error';

const PUBLIC_ERRORS: Readonly<Record<PublicErrorCode, Omit<PublicError, 'code'>>> = {
  upstream_unavailable: { httpStatus: 503, message: 'The model provider is temporarily unavailable. Retry later.' },
  upstream_misconfigured: {
    httpStatus: 502,
    message: 'The gateway is not configured correctly for this model provider.',
  },
  upstream_rejected: { httpStatus: 422, message: 'The model provider rejected the request.' },
  cancelled: { httpStatus: 499, message: 'The request was cancelled.' },
  deadline_exceeded: { httpStatus: 504, message: 'The request took longer than the gateway allows.' },
  shutting_down: { httpStatus: 503, message: 'The gateway instance is restarting. Retry the request.' },
  internal_error: { httpStatus: 500, message: 'Internal error.' },
};

const KIND_TO_PUBLIC: Readonly<Record<ErrorKind, PublicErrorCode>> = {
  rate_limit: 'upstream_unavailable',
  overloaded: 'upstream_unavailable',
  server: 'upstream_unavailable',
  network: 'upstream_unavailable',
  timeout: 'upstream_unavailable',
  auth: 'upstream_misconfigured',
  quota_exhausted: 'upstream_misconfigured',
  model_unavailable: 'upstream_misconfigured',
  invalid_request: 'upstream_rejected',
  aborted: 'cancelled',
  unknown: 'internal_error',
};

export function publicError(code: PublicErrorCode): PublicError {
  return { code, ...PUBLIC_ERRORS[code] };
}

/**
 * Maps any failure to its public form. An aborted request is reported by its abort cause (the
 * signal knows why it fired); anything that is not a `ProviderError` is an internal bug.
 */
export function toPublicError(error: unknown, signal: AbortSignal): PublicError {
  const cause = abortCauseOf(signal);
  if (cause === 'deadline') return publicError('deadline_exceeded');
  if (cause === 'shutdown') return publicError('shutting_down');
  if (cause !== undefined) return publicError('cancelled');
  if (error instanceof ProviderError) return publicError(KIND_TO_PUBLIC[error.kind]);
  return publicError('internal_error');
}
