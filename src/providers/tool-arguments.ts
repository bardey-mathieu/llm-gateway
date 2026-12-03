/**
 * Parses a tool call's streamed arguments. Models sometimes emit invalid JSON, or nothing at all
 * for a tool without parameters: an empty string means `{}`, anything that is not a JSON object
 * means `undefined` (the caller decides whether that is an error).
 */
export function parseToolArguments(raw: string): Record<string, unknown> | undefined {
  if (raw.trim() === '') return {};
  try {
    const value: unknown = JSON.parse(raw);
    return typeof value === 'object' && value !== null && !Array.isArray(value)
      ? (value as Record<string, unknown>)
      : undefined;
  } catch {
    return undefined;
  }
}
