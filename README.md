# llm-gateway

[![CI](https://github.com/bardey-mathieu/llm-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/bardey-mathieu/llm-gateway/actions/workflows/ci.yml)

A streaming gateway in front of **OpenAI, OpenAI-compatible, Anthropic and Google** models: one SSE
contract for clients, server-side tool calls, failover that never shows two answers, real
cancellation and exact token usage.

Calling one model from one provider is easy. Production is the rest. Each provider streams a
different protocol, fails in its own ways and reports usage at a different moment. A client
disconnects in the middle of an answer. A provider runs out of credits on a Saturday night. A model
is retired on a known date. A tool call arrives in twelve fragments. This repository makes each of
those cases an explicit, tested rule.

It is a from-scratch rewrite of patterns from the multi-provider chat backend of a consumer AI app
I worked on (2025–2026). No code or data from that product is included.

## The principle: adapters translate, one orchestrator decides

Provider adapters are pure translators: canonical messages in, normalized events out, every
failure turned into a typed `ProviderError`. They never write to the client, retry, bill or log.
A single orchestrator runs the tool loop, applies the retry and failover policy and keeps the usage
ledger. The HTTP layer only frames events and owns the request's lifetime (deadline, disconnect,
cancel). Every provider therefore gets the same guarantees, and they are tested once.

## Guarantees

| Guarantee                                                                | How                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| A client never sees two different starts of an answer                    | Retry and failover happen only while nothing from the failed call reached the client. After the first visible token, a failure ends the stream.                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Each request ends with exactly one terminal event                        | `meta`, content and tool events, `usage`, then `done` or `error`. The SSE writer refuses to write after the terminal event.                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| A disconnected client stops costing money                                | The request's `AbortSignal` fires on socket close and is passed to the SDK call and to the tools. Tested end to end: the upstream connection is closed.                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Usage is recorded for every request, including failed and cancelled ones | The usage sink is called from a `finally`. An interrupted call keeps the input count the provider reported and the larger of its reported and estimated output, flagged `estimated: true`.                                                                                                                                                                                                                                                                                                                                                                               |
| Usage is not lost on OpenAI-style streams                                | The stream is read to its end: with `include_usage`, the usage chunk comes **after** the `finish_reason` chunk.                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Provider messages never reach clients                                    | Errors become one of seven public codes with fixed messages. Upstream messages, request ids and account details stay in the logs.                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Errors are classified without reading message text, with one exception   | Status codes, error body types (`overloaded_error`, `billing_error`, `insufficient_quota`) and error classes. A message containing "503" is not a 503. The single, narrow exception (Anthropic credit exhaustion) is explained below.                                                                                                                                                                                                                                                                                                                                    |
| Retries are owned by the gateway only                                    | OpenAI and Anthropic SDK retries are disabled (`maxRetries: 0`), otherwise 2 gateway attempts × 3 SDK attempts would make 6 calls per model. The Google SDK does not retry by default.                                                                                                                                                                                                                                                                                                                                                                                   |
| A model can be retired on a date without a redeploy                      | Scheduled aliases are resolved on every request against an injectable clock. Alias cycles, unknown targets and unknown fallbacks fail at startup.                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Money is integer arithmetic                                              | Prices are integers in micro-USD per million tokens. The cost is rounded up once per call, and each call is priced with its own model (failover mixes models).                                                                                                                                                                                                                                                                                                                                                                                                           |
| Prompt-cache reads and writes are billed at their own prices             | Each adapter reads its provider's cache counters into `cachedInputTokens` (`cached_tokens`, `prompt_cache_hit_tokens`, `cache_read_input_tokens`, `cachedContentTokenCount`) and `cacheWriteInputTokens` (`cache_write_tokens`, `cache_creation_input_tokens`). On providers that cache automatically, most of the history a tool loop resends is a cache hit (up to 30 times cheaper than regular input), and OpenAI bills the new suffix as a cache write (1.25x) by default since GPT-5.6. A model without a read or write price bills those tokens as regular input. |
| Tool loops are bounded and never crash the request                       | Turn cap (`tool_limit`), per-tool timeout. Unknown tools, invalid JSON arguments and tool crashes are reported to the model, not to the client.                                                                                                                                                                                                                                                                                                                                                                                                                          |

## Architecture

```mermaid
flowchart LR
  client([Client]) -- "POST /v1/chat" --> http
  subgraph gateway [llm-gateway]
    http[HTTP layer<br/>auth · rate limit · SSE<br/>deadline · disconnect · cancel]
    orch[Orchestrator<br/>tool loop · retry · failover<br/>usage ledger]
    reg[(Model registry<br/>aliases · fallbacks · prices)]
    tools[Tools<br/>web_search · citations]
    ad0[OpenAI Responses adapter]
    ad1[OpenAI-compatible adapter]
    ad2[Anthropic adapter]
    ad3[Google adapter]
    sink[Usage sink]
    http --> orch
    http --> reg
    orch --> tools
    orch --> ad0 & ad1 & ad2 & ad3
    http --> sink
  end
  ad0 --> p0[(OpenAI)]
  ad1 --> p1[(DeepSeek, Together,<br/>xAI, local servers...)]
  ad2 --> p2[(Anthropic)]
  ad3 --> p3[(Gemini)]
  cancel([POST /v1/requests/:id/cancel]) --> bus[Cancel bus] --> http
```

## How it works

### The SSE contract

```text
event: meta            {"requestId":"…","protocol":1}
event: fallback        {"from":"general","to":"general-backup","reason":"overloaded"}   (optional)
event: reasoning_delta {"text":"…"}                                                      (optional)
event: text_delta      {"text":"…"}
event: tool_started    {"callId":"…","name":"web_search"}
event: tool_finished   {"callId":"…","name":"web_search","ok":true,"citations":[{"n":1,"url":"…","title":"…"}]}
event: usage           {"model":"general","usage":{…,"estimated":false},"costMicroUsd":1234}
event: done            {"finishReason":"stop"}    or    event: error {"code":"upstream_unavailable","message":"…"}
```

A `: keep-alive` comment is sent every 15 s, so proxies do not close a connection that stays
silent while a tool runs. Slow readers get backpressure: the writer waits for `drain` instead of
buffering the whole answer. `"stream": false` runs the same code path and returns the aggregated
JSON. Its request id only arrives with the response, so a non-streaming request is cancelled by
closing the connection, not through the cancel endpoint.

### Retry and failover

For each model call, the orchestrator tracks whether anything visible (text or reasoning) has
reached the client. Tool-call fragments are not visible: a call that fails after them can still
be retried.

| Error kind                                                 | Same model again | Next model of the chain |
| ---------------------------------------------------------- | :--------------: | :---------------------: |
| `rate_limit`, `overloaded`, `server`, `network`, `timeout` |   yes, backoff   |           yes           |
| `auth`, `quota_exhausted`, `model_unavailable` (404)       |        no        |           yes           |
| `invalid_request`                                          |        no        |   no (fails anywhere)   |
| `aborted`, `unknown`                                       |        no        |           no            |

A 404 is never the client's doing (it does not choose upstream model ids): it means a retired
model or a catalog mistake, so it fails over and is reported as `upstream_misconfigured`. Gemini
returns an invalid API key as a plain 400; the adapter reads the reason in the structured error
body so that it counts as `auth`. `unknown` covers what cannot be classified (malformed stream
data, unexpected error types): no guess is made.

Running out of credits is the outage a fallback chain is for, and providers report it unevenly.
OpenAI sends a 429 with the `insufficient_quota` code, and Anthropic may send a `billing_error`.
Anthropic is also known to send a plain 400 `invalid_request_error` whose only clue is the message
("credit balance is too low"). That one case is the gateway's single deliberate text check: one
provider, one status, one error type, the structured `error.message` field. Gemini reports
exhausted prepaid credits as 429 `RESOURCE_EXHAUSTED`, which reads as a rate limit: the model is
retried once more before the chain moves on, and the client sees `upstream_unavailable`.

The backoff is exponential with jitter. A `Retry-After` longer than the maximum backoff skips
straight to the next model. An attempt that sends nothing within `FIRST_EVENT_TIMEOUT_MS` is
abandoned and counts as a timeout. Models that may think silently for longer before their first
token get their own `firstEventTimeoutMs` in the catalog. A stream that closes without a finish
reason is treated as cut, not completed. Once a call completed or showed output, the rest of the
request stays on that model: the history now holds its tool-call ids and reasoning state.

### Provider details handled

- **OpenAI (Responses API)**: recent OpenAI reasoning models refuse function tools on Chat
  Completions, so OpenAI itself goes through `/v1/responses`. The gateway is stateless: every call
  sets `store: false` and asks for `reasoning.encrypted_content`, and a tool-loop turn's output
  items (encrypted reasoning, function calls) are sent back verbatim on the next call, taken from
  `output_item.done` because the `added` item may be incomplete. Function calls are keyed by
  `output_index`, shared with reasoning and message items. Errors arrive mid-stream with a code and
  no HTTP status, as an `error` event or a `response.failed` that still reports usage.
- **OpenAI-compatible** (Chat Completions): tool-call arguments arrive as fragments keyed by
  `index`. Usage arrives in a trailing chunk with empty `choices`. 429 means either "slow down" or
  "out of credits", told apart by `insufficient_quota`. Reasoning models need `max_completion_tokens`, some
  compatible servers only know `max_tokens` (per provider setting). Providers that stream
  `reasoning_content` may require it back during a tool loop, while others reject it (per model
  `replayContinuation`).
- **Anthropic**: thinking blocks and their signatures must be sent back on the next tool-loop
  call. All tool results of one turn go in a single user message. `output_tokens` is cumulative.
  Errors sent inside the stream have no HTTP status, only an error type.
- **Google**: there is no "tool calls" finish reason (a turn that calls functions ends with
  `STOP`). Function-call parts carry a `thoughtSignature` that must be replayed, so the model's
  parts are kept verbatim. Thinking tokens are reported apart from `candidatesTokenCount` but
  billed as output. Function calls may come without ids: ids are minted locally and never sent back.

Provider-specific replay state travels as an opaque `continuation` on the assistant message. Only
the adapter that produced it reads it.

### Citations across tool rounds

Sources are numbered per request, deduplicated by URL. A page found again in a later search keeps
its `[n]`, and a new page never reuses a number the model has already seen.

## Repository layout

```text
src/
  domain/         canonical messages, events, errors (kinds, policy, public codes), usage and cost
  registry/       catalog schema (zod) and model registry: aliases, scheduled switches, validation
  providers/      adapters (OpenAI Responses, OpenAI-compatible, Anthropic, Google, scripted fake),
                  error classifier
  orchestrator/   tool loop, retry and failover, usage ledger
  tools/          tool port, web_search (fake backend), request-wide citations
  http/           Fastify app, SSE writer, API keys, rate limiter, cancel registry and bus
  usage/          usage sink port (structured log implementation)
  config.ts       environment, validated (the only reader of process.env)
  main.ts         composition root
config/
  models.json            demo catalog: scripted models, no API key needed
  models.example.json    real providers (ids and prices to check before use)
test/
  *.test.ts              unit tests: no network
  gateway.int.test.ts    real server and real SDKs against local fake provider servers
  live.smoke.test.ts     real server against the real providers (manual, costs a few cents)
```

## Run it locally

Requires Node.js 24+.

```bash
npm install
npm test                    # unit tests, no network
npm run test:integration    # real SDKs against local fake provider servers, no internet needed
npm run check               # typecheck, lint, format, unit tests, build

cp .env.example .env        # set API_KEYS to the hash of a key of your choice
npm run build && npm start  # demo catalog: works without any provider key
```

```bash
curl -N http://localhost:8080/v1/chat \
  -H "authorization: Bearer <your key>" -H "content-type: application/json" \
  -d '{"model":"demo-fast","messages":[{"role":"user","content":"search: ocean tides"}]}'
```

To use real providers, point `MODELS_FILE` to a catalog such as `config/models.example.json` and
set the provider keys it names.

Before relying on a catalog, run the smoke test against the real providers. For each model whose
provider key is set (the others are skipped), it checks that the model id exists, the key
authenticates, an answer streams with usage reported by the provider, a tool round is accepted
(with the replayed reasoning, where the model produces some), and a client disconnect stops the
call. It is never run in CI: it costs a few cents and depends on third parties. Keys are read
from the environment and never printed.

```bash
OPENAI_API_KEY=... ANTHROPIC_API_KEY=... GEMINI_API_KEY=... npm run smoke
SMOKE_MODELS_FILE=config/my-models.json npm run smoke   # another catalog
```

It has already paid for itself: it showed that the live Gemini streaming endpoint wraps its error
body once more than the unit-test fixture assumed, so an invalid key was reported as a rejected
request instead of a misconfiguration.

## Deploying on Google Cloud Run (outline)

- Build the image from the `Dockerfile` (single bundled file on distroless, non-root), push it to
  Artifact Registry, and deploy with provider keys and `API_KEYS` from Secret Manager.
- Set the request timeout above `REQUEST_TIMEOUT_MS`, and keep the default HTTP/1.1 streaming
  (SSE responses are not buffered by Cloud Run).
- With more than one instance, the rate limiter and the cancel registry are per instance. Put a
  shared store behind `RateLimiter`, and a pub/sub behind `CancelBus`, so that a cancel request
  reaches the instance that runs the stream.
- On `SIGTERM`, the server stops accepting connections and gives running requests
  `SHUTDOWN_GRACE_MS` (8 s, under Cloud Run's 10 s) to finish. It then aborts the rest: each one
  ends with a `shutting_down` error event and still records its usage before the process exits.

## Not included (on purpose)

- **Conversation storage.** The gateway is stateless: the client sends the history. Persisting
  messages (and writing them only after the stream ended) belongs to the application.
- **Budgets and quotas per key.** The `UsageSink` receives every request's usage and cost. A
  reserve-then-settle budget (reserve an estimate before the call, settle on actual usage,
  idempotent by request id) plugs in there, with a database.
- **Distributed rate limiting and cross-instance cancel.** Both are ports with in-memory
  implementations (see above).
- **Multimodal input, image or audio generation, embeddings.** Text chat only.
- **Content-based routing** ("use the cheap model for short questions"). Keyword heuristics route
  badly. The client picks a model or an alias.
- **A real search backend.** `web_search` runs on a deterministic fake. Any search API fits
  behind `SearchBackend`.
- **Prompt caching on Anthropic.** The gateway sends no `cache_control`, so Anthropic caches
  nothing unless a model's `extraParams` turn it on; add a `cacheWriteMicroUsdPerMTok` to that
  model when doing so (the example catalog has none for Anthropic), or writes are billed as
  regular input. A model has one write price: writes with the 1-hour TTL, dearer than the default
  5-minute ones, are billed at it.
- **Per-TTL cache write prices on OpenAI.** The Responses API accepts a 12-hour cache retention
  (`prompt_cache_options.ttl`, settable through `extraParams`) besides the default 30 minutes, and
  reports writes per TTL. The catalog has one write price per model, applied to both.
- **Long-context price tiers.** Some models bill large prompts at a higher rate (OpenAI above 272K
  input tokens, for instance). The catalog has one price per model: such calls are undercounted.
- **Provider-side conversation state** (`previous_response_id`, `store: true`, conversations).
  The client sends the history and the gateway stores nothing: any instance can serve any request.
  Nothing is stored for later retrieval through a provider's API either (`store: false` on
  OpenAI); each provider's own data-retention policy still applies.
- **OpenAI-compatible API for clients.** The gateway defines its own smaller contract, with
  failover and tool events that the OpenAI format has no place for.

## License

MIT, see [LICENSE](LICENSE).
