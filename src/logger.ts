/**
 * The subset of a structured logger the core needs. Fastify's pino logger satisfies it; tests pass
 * a silent or recording one. Errors are logged as `err` so pino serializes their stack and cause.
 */
export interface Logger {
  info(fields: object, message: string): void;
  warn(fields: object, message: string): void;
  error(fields: object, message: string): void;
}

export const silentLogger: Logger = {
  info: () => undefined,
  warn: () => undefined,
  error: () => undefined,
};
