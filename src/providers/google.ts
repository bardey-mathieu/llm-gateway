import { ApiError, type Content, type GenerateContentResponse, GoogleGenAI, type Part } from '@google/genai';
import type { FinishReason, ProviderEvent } from '../domain/events.js';
import { type ChatMessage, type ToolSpec, isLocalToolCallId } from '../domain/messages.js';
import { type KindRefiner, guardStream } from './classify.js';
import { parseToolArguments } from './tool-arguments.js';
import type { ModelCall, ProviderAdapter } from './types.js';

/**
 * Continuation state: the model turn's parts exactly as received. Function-call parts carry a
 * `thoughtSignature` that recent Gemini models require back on the next call of the tool loop;
 * replaying the parts verbatim is the only form the API documents as safe.
 */
interface GoogleContinuation {
  parts: Part[];
}

function isGoogleContinuation(value: unknown): value is GoogleContinuation {
  return Array.isArray((value as GoogleContinuation | undefined)?.parts);
}

export interface GoogleRequest {
  systemInstruction?: string;
  contents: Content[];
}

export function toGoogleRequest(messages: readonly ChatMessage[]): GoogleRequest {
  const systemInstruction = messages
    .filter((m) => m.role === 'system')
    .map((m) => m.content)
    .join('\n\n');
  const contents: Content[] = [];
  // Ids minted by the gateway for calls the API returned without one are never sent back.
  const apiId = (id: string) => (isLocalToolCallId(id) ? {} : { id });

  for (const message of messages) {
    switch (message.role) {
      case 'system':
        break;
      case 'user':
        contents.push({ role: 'user', parts: [{ text: message.content }] });
        break;
      case 'assistant': {
        if (isGoogleContinuation(message.continuation)) {
          contents.push({ role: 'model', parts: message.continuation.parts });
          break;
        }
        const parts: Part[] = [];
        if (message.content !== '') parts.push({ text: message.content });
        for (const call of message.toolCalls ?? []) {
          parts.push({
            functionCall: { ...apiId(call.id), name: call.name, args: parseToolArguments(call.arguments) ?? {} },
          });
        }
        if (parts.length > 0) contents.push({ role: 'model', parts });
        break;
      }
      case 'tool': {
        const part: Part = {
          functionResponse: { ...apiId(message.toolCallId), name: message.name, response: { output: message.content } },
        };
        // Results of one model turn go together in a single user turn, like the calls they answer.
        const previous = contents.at(-1);
        if (previous?.role === 'user' && previous.parts?.[0]?.functionResponse) previous.parts.push(part);
        else contents.push({ role: 'user', parts: [part] });
        break;
      }
    }
  }
  return { ...(systemInstruction && { systemInstruction }), contents };
}

export function toGoogleTools(tools: readonly ToolSpec[]) {
  return [
    {
      functionDeclarations: tools.map((tool) => ({
        name: tool.name,
        description: tool.description,
        parametersJsonSchema: tool.parameters,
      })),
    },
  ];
}

const BLOCKED = new Set([
  'SAFETY',
  'RECITATION',
  'BLOCKLIST',
  'PROHIBITED_CONTENT',
  'SPII',
  'IMAGE_SAFETY',
  'IMAGE_PROHIBITED_CONTENT',
]);

function finishReason(raw: string | undefined, sawToolCall: boolean, promptBlocked: boolean): FinishReason {
  // Gemini has no "tool calls" finish reason: a turn that calls functions ends with STOP.
  if (sawToolCall) return 'tool_calls';
  if (promptBlocked || (raw !== undefined && BLOCKED.has(raw))) return 'content_filter';
  if (raw === 'MAX_TOKENS') return 'length';
  return 'stop';
}

type ResponseChunk = Pick<GenerateContentResponse, 'candidates' | 'usageMetadata' | 'promptFeedback'>;

/** Pure translation of a generateContentStream response; unit-tested on recorded chunk shapes. */
export async function* translateGoogleStream(chunks: AsyncIterable<ResponseChunk>): AsyncGenerator<ProviderEvent> {
  const parts: Part[] = [];
  let toolCount = 0;
  let rawFinish: string | undefined;
  let promptBlocked = false;

  for await (const chunk of chunks) {
    if (chunk.promptFeedback?.blockReason) promptBlocked = true;
    if (chunk.usageMetadata) {
      const thoughts = chunk.usageMetadata.thoughtsTokenCount ?? 0;
      // Running total for the stream so far (the orchestrator keeps the latest, never sums), sent
      // as it arrives so an interrupted stream keeps its exact input count. Unlike OpenAI and
      // Anthropic, candidatesTokenCount excludes thinking, which is billed as output too.
      yield {
        type: 'usage',
        usage: {
          // promptTokenCount includes the cached part, reported in cachedContentTokenCount.
          inputTokens: chunk.usageMetadata.promptTokenCount ?? 0,
          cachedInputTokens: chunk.usageMetadata.cachedContentTokenCount ?? 0,
          // Implicit caching has no write charge (explicit caches bill storage, out of scope).
          cacheWriteInputTokens: 0,
          outputTokens: (chunk.usageMetadata.candidatesTokenCount ?? 0) + thoughts,
          reasoningTokens: thoughts,
          estimated: false,
        },
      };
    }
    const candidate = chunk.candidates?.[0];
    if (!candidate) continue;
    if (candidate.finishReason) rawFinish = candidate.finishReason;
    for (const part of candidate.content?.parts ?? []) {
      parts.push(part);
      if (part.text && part.thought) yield { type: 'reasoning', text: part.text };
      else if (part.text) yield { type: 'text', text: part.text };
      if (part.functionCall?.name) {
        const index = toolCount++;
        yield {
          type: 'tool_call_delta',
          index,
          // No id from the API: the orchestrator mints one, unique within the request.
          ...(part.functionCall.id && { id: part.functionCall.id }),
          name: part.functionCall.name,
          argumentsDelta: JSON.stringify(part.functionCall.args ?? {}),
        };
      }
    }
  }

  if (rawFinish !== undefined || promptBlocked || toolCount > 0) {
    yield { type: 'finish', reason: finishReason(rawFinish, toolCount > 0, promptBlocked) };
  }
  if (parts.length > 0) yield { type: 'continuation', state: { parts } satisfies GoogleContinuation };
}

/**
 * The SDK's ApiError only keeps the HTTP status. For an HTTP error response, its message is the
 * response body serialized as JSON (errors sent mid-stream carry a prefixed message, which is not
 * parsed: an invalid key always fails when the stream opens). That body is structured
 * (google.rpc.Status), so reading its `details[].reason` is not matching free text. It matters for
 * one case: an invalid or expired API key comes back as a plain 400 INVALID_ARGUMENT, which would
 * otherwise look like a bad request and never fail over.
 *
 * The streaming endpoint wraps that Status once more: `{"error":{"message":"<the Status as JSON>",
 * "code":400,"status":"Bad Request"}}` (observed against the live API). Both forms are read.
 */
export const refineGoogle: KindRefiner = (error) => {
  if (!(error instanceof ApiError)) return undefined;
  const outer = parseErrorBody(error.message);
  const details =
    outer?.details ?? (typeof outer?.message === 'string' ? parseErrorBody(outer.message)?.details : undefined);
  if (!Array.isArray(details)) return undefined;
  const reasons = details.map((detail) => (detail as { reason?: unknown } | null)?.reason);
  if (reasons.includes('API_KEY_INVALID') || reasons.includes('API_KEY_EXPIRED')) return 'auth';
  return undefined;
};

/** The `error` member of a JSON error body, or undefined when the text is not one. */
function parseErrorBody(text: string): { message?: unknown; details?: unknown } | undefined {
  try {
    const body = JSON.parse(text) as { error?: unknown } | null;
    return typeof body?.error === 'object' && body.error !== null ? body.error : undefined;
  } catch {
    return undefined;
  }
}

export interface GoogleOptions {
  provider: string;
  apiKey: string;
  baseUrl?: string | undefined;
}

export function createGoogleAdapter(options: GoogleOptions): ProviderAdapter {
  // Unlike the other two SDKs, this one does not retry unless `httpOptions.retryOptions` is set,
  // so nothing needs disabling. Its automatic continuation (on by default) only resumes a stream
  // from a server-issued continuation token, without repeating content, so it is left on.
  const client = new GoogleGenAI({
    apiKey: options.apiKey,
    ...(options.baseUrl && { httpOptions: { baseUrl: options.baseUrl } }),
  });
  return {
    provider: options.provider,
    stream(call: ModelCall, signal: AbortSignal) {
      return guardStream(
        options.provider,
        signal,
        async () => {
          const request = toGoogleRequest(call.messages);
          const stream = await client.models.generateContentStream({
            model: call.providerModel,
            contents: request.contents,
            config: {
              // Google takes generation options in `config`, so extra parameters go there.
              ...call.extraParams,
              ...(request.systemInstruction && { systemInstruction: request.systemInstruction }),
              maxOutputTokens: call.maxOutputTokens,
              ...(call.tools.length > 0 && { tools: toGoogleTools(call.tools) }),
              abortSignal: signal,
            },
          });
          return translateGoogleStream(stream);
        },
        refineGoogle,
      );
    },
  };
}
