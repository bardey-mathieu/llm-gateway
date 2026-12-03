import { type IncomingMessage, type ServerResponse, createServer } from 'node:http';
import type { AddressInfo } from 'node:net';

export interface RecordedRequest {
  method: string;
  path: string;
  headers: IncomingMessage['headers'];
  body: Record<string, unknown>;
}

export interface Upstream {
  url: string;
  requests: RecordedRequest[];
  /** Resolves when a response is closed by the client before the upstream ended it. */
  clientAborted: Promise<void>;
  close(): Promise<void>;
}

type Handler = (request: RecordedRequest, res: ServerResponse, index: number) => void | Promise<void>;

/** Local HTTP server standing in for a provider API; the real SDKs talk to it. */
export async function startUpstream(handler: Handler): Promise<Upstream> {
  const requests: RecordedRequest[] = [];
  let markAborted: () => void = () => undefined;
  const clientAborted = new Promise<void>((resolve) => (markAborted = resolve));

  const server = createServer(async (req, res) => {
    let raw = '';
    for await (const chunk of req) raw += String(chunk);
    const recorded: RecordedRequest = {
      method: req.method ?? '',
      path: req.url ?? '',
      headers: req.headers,
      body: raw ? (JSON.parse(raw) as Record<string, unknown>) : {},
    };
    requests.push(recorded);
    res.on('close', () => {
      if (!res.writableFinished) markAborted();
    });
    await handler(recorded, res, requests.length - 1);
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${port}`,
    requests,
    clientAborted,
    close: () =>
      new Promise((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      }),
  };
}

function sseHead(res: ServerResponse) {
  res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache' });
}

/** Chat Completions wire format: `data:` lines, then the [DONE] sentinel. */
export function openAIStream(res: ServerResponse, chunks: object[], options: { hang?: boolean } = {}) {
  sseHead(res);
  for (const chunk of chunks) {
    res.write(
      `data: ${JSON.stringify({ id: 'chatcmpl-1', object: 'chat.completion.chunk', created: 1, model: 'm', ...chunk })}\n\n`,
    );
  }
  if (options.hang) return;
  res.end('data: [DONE]\n\n');
}

/** Messages API wire format: named events. */
export function anthropicStream(
  res: ServerResponse,
  events: Array<{ type: string } & Record<string, unknown>>,
  options: { hang?: boolean } = {},
) {
  sseHead(res);
  for (const event of events) res.write(`event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`);
  if (!options.hang) res.end();
}

/** Responses API wire format: named events, each data payload repeating its type. */
export function responsesStream(
  res: ServerResponse,
  events: Array<{ type: string } & Record<string, unknown>>,
  options: { hang?: boolean } = {},
) {
  sseHead(res);
  events.forEach((event, sequence) => {
    res.write(`event: ${event.type}\ndata: ${JSON.stringify({ ...event, sequence_number: sequence })}\n\n`);
  });
  if (!options.hang) res.end();
}

/** generateContent `alt=sse` wire format: `data:` lines separated by CRLF pairs. */
export function geminiStream(res: ServerResponse, chunks: object[], options: { hang?: boolean } = {}) {
  sseHead(res);
  for (const chunk of chunks) res.write(`data: ${JSON.stringify(chunk)}\r\n\r\n`);
  if (!options.hang) res.end();
}

export function jsonError(res: ServerResponse, status: number, body: object) {
  res.writeHead(status, { 'content-type': 'application/json' });
  res.end(JSON.stringify(body));
}

export function anthropicMessageStart(inputTokens: number) {
  return {
    type: 'message_start',
    message: {
      id: 'msg_1',
      type: 'message',
      role: 'assistant',
      model: 'm',
      content: [],
      stop_reason: null,
      stop_sequence: null,
      usage: { input_tokens: inputTokens, output_tokens: 1 },
    },
  };
}
