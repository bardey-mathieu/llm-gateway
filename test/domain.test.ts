import { describe, expect, it } from 'vitest';
import { ProviderError, RequestAborted, abortCauseOf, toPublicError } from '../src/domain/errors.js';
import { addUsage, costMicroUsd, estimateUsage } from '../src/domain/usage.js';
import { createDemoAdapter } from '../src/providers/fake.js';
import { collect } from './helpers.js';
import { CitationRegistry } from '../src/tools/citations.js';
import { createWebSearchTool, fakeSearchBackend } from '../src/tools/web-search.js';

describe('usage', () => {
  it('prices in integer micro-USD, rounding up once on the total', () => {
    const pricing = { inputMicroUsdPerMTok: 150_000, outputMicroUsdPerMTok: 600_000 }; // 0.15 / 0.60 USD per M
    const usage = {
      inputTokens: 1_000,
      cachedInputTokens: 0,
      cacheWriteInputTokens: 0,
      outputTokens: 1_001,
      reasoningTokens: 0,
      estimated: false,
    };
    // 1000 × 0.15 + 1001 × 0.6 = 750.6 micro-USD, rounded up once: 751.
    expect(costMicroUsd(usage, pricing)).toBe(751);
    expect(
      costMicroUsd(
        { ...usage, inputTokens: 1, cachedInputTokens: 0, cacheWriteInputTokens: 0, outputTokens: 0 },
        pricing,
      ),
    ).toBe(1);
    expect(
      costMicroUsd(
        { ...usage, inputTokens: 0, cachedInputTokens: 0, cacheWriteInputTokens: 0, outputTokens: 0 },
        pricing,
      ),
    ).toBe(0);
  });

  it('stays exact beyond 2^53 and never throws on odd figures', () => {
    const huge = {
      inputTokens: 1e10,
      cachedInputTokens: 0,
      cacheWriteInputTokens: 0,
      outputTokens: 1,
      reasoningTokens: 0,
      estimated: false,
    };
    // 1e10 × 1e9 = 1e19 (beyond 2^53), plus 1 × 1 = 1e19 + 1, divided by 1e6 and rounded up.
    expect(costMicroUsd(huge, { inputMicroUsdPerMTok: 1e9, outputMicroUsdPerMTok: 1 })).toBe(1e13 + 1);
    const odd = {
      inputTokens: Number.NaN,
      cachedInputTokens: 0,
      cacheWriteInputTokens: 0,
      outputTokens: 1.2,
      reasoningTokens: 0,
      estimated: true,
    };
    expect(costMicroUsd(odd, { inputMicroUsdPerMTok: 5, outputMicroUsdPerMTok: 1_000_000 })).toBe(2);
  });

  it('adds usages and keeps the estimated flag sticky', () => {
    const exact = {
      inputTokens: 1,
      cachedInputTokens: 1,
      cacheWriteInputTokens: 0,
      outputTokens: 2,
      reasoningTokens: 1,
      estimated: false,
    };
    expect(addUsage(exact, { ...exact, estimated: true })).toEqual({
      inputTokens: 2,
      cachedInputTokens: 2,
      cacheWriteInputTokens: 0,
      outputTokens: 4,
      reasoningTokens: 2,
      estimated: true,
    });
  });

  it('estimates from characters, tool calls included, and flags it', () => {
    const usage = estimateUsage(
      [
        { role: 'user', content: '12345678' },
        { role: 'assistant', content: '', toolCalls: [{ id: 'x', name: 'abcd', arguments: '{}' }] },
      ],
      'abcde',
    );
    expect(usage).toEqual({
      inputTokens: 4,
      cachedInputTokens: 0,
      cacheWriteInputTokens: 0,
      outputTokens: 2,
      reasoningTokens: 0,
      estimated: true,
    });
  });
});

describe('public errors', () => {
  const live = new AbortController().signal;

  it('map provider failures to fixed public messages', () => {
    expect(toPublicError(new ProviderError('p', 'rate_limit', 'internal detail'), live)).toEqual({
      code: 'upstream_unavailable',
      httpStatus: 503,
      message: 'The model provider is temporarily unavailable. Retry later.',
    });
    expect(toPublicError(new ProviderError('p', 'auth', 'x'), live).code).toBe('upstream_misconfigured');
    expect(toPublicError(new Error('bug'), live).code).toBe('internal_error');
  });

  it('report aborted requests by their cause', () => {
    const deadline = new AbortController();
    deadline.abort(new RequestAborted('deadline'));
    expect(toPublicError(new ProviderError('p', 'aborted', 'x'), deadline.signal).code).toBe('deadline_exceeded');
    const plain = new AbortController();
    plain.abort();
    expect(abortCauseOf(plain.signal)).toBe('cancelled');
    expect(abortCauseOf(live)).toBeUndefined();
  });
});

describe('citations and web_search', () => {
  it('numbers sources per request and deduplicates by URL, ignoring the fragment', () => {
    const registry = new CitationRegistry();
    expect(registry.add('https://a.test/x', 'A').n).toBe(1);
    expect(registry.add('https://b.test/', 'B').n).toBe(2);
    expect(registry.add('https://a.test/x#section', 'A again').n).toBe(1);
    expect(registry.all().map((c) => c.url)).toEqual(['https://a.test/x', 'https://b.test/']);
  });

  it('formats results with their markers and validates arguments', async () => {
    const tool = createWebSearchTool(fakeSearchBackend, 1);
    const context = { signal: new AbortController().signal, citations: new CitationRegistry() };
    const result = await tool.execute({ query: 'solar wind' }, context);
    expect(result.content).toBe(
      '[1] About solar wind (https://example.org/articles/solar-wind)\nA short article about solar wind.',
    );
    await expect(tool.execute({ query: '   ' }, context)).rejects.toThrow('expected {"query"');
    await expect(tool.execute({}, context)).rejects.toThrow('expected {"query"');
  });

  it('says so when nothing is found', async () => {
    const tool = createWebSearchTool({ search: async () => [] });
    const result = await tool.execute(
      { query: 'x' },
      { signal: new AbortController().signal, citations: new CitationRegistry() },
    );
    expect(result).toEqual({ content: 'No results.', citations: [] });
  });
});

describe('shutdown error and demo adapter', () => {
  it('reports a shutdown abort as shutting_down (503)', () => {
    const controller = new AbortController();
    controller.abort(new RequestAborted('shutdown'));
    expect(toPublicError(new ProviderError('p', 'aborted', 'x'), controller.signal)).toMatchObject({
      code: 'shutting_down',
      httpStatus: 503,
    });
  });

  it('keeps no call history in the demo adapter (it runs in the server)', async () => {
    const demo = createDemoAdapter('demo');
    const call = {
      providerModel: 'd',
      messages: [{ role: 'user' as const, content: 'hi' }],
      tools: [],
      maxOutputTokens: 10,
      extraParams: {},
    };
    for (let i = 0; i < 3; i++) await collect(demo.stream(call, new AbortController().signal));
    expect(demo.calls).toEqual([]);
  });
});

describe('cached input pricing', () => {
  const pricing = {
    inputMicroUsdPerMTok: 1_320_000,
    cachedInputMicroUsdPerMTok: 44_000,
    outputMicroUsdPerMTok: 3_960_000,
  };

  it('bills cache hits at the cached price and the rest at the input price', () => {
    // 1M input of which 900k cached: 100k × 1.32 + 900k × 0.044 + 10k × 3.96 = 132000 + 39600 + 39600 micro-USD.
    const usage = {
      inputTokens: 1_000_000,
      cachedInputTokens: 900_000,
      cacheWriteInputTokens: 0,
      outputTokens: 10_000,
      reasoningTokens: 0,
      estimated: false,
    };
    expect(costMicroUsd(usage, pricing)).toBe(211_200);
    // Without the cache price, the same call costs about 3.4 times more.
    expect(costMicroUsd({ ...usage, cachedInputTokens: 0 }, pricing)).toBe(1_359_600);
  });

  it('bills cached tokens as regular input when the model has no cache price', () => {
    const usage = {
      inputTokens: 1_000_000,
      cachedInputTokens: 1_000_000,
      cacheWriteInputTokens: 0,
      outputTokens: 0,
      reasoningTokens: 0,
      estimated: false,
    };
    expect(costMicroUsd(usage, { inputMicroUsdPerMTok: 2_000_000, outputMicroUsdPerMTok: 0 })).toBe(2_000_000);
  });

  it('never counts more cached tokens than input tokens', () => {
    const odd = {
      inputTokens: 100,
      cachedInputTokens: 500,
      cacheWriteInputTokens: 0,
      outputTokens: 0,
      reasoningTokens: 0,
      estimated: false,
    };
    expect(
      costMicroUsd(odd, { inputMicroUsdPerMTok: 1_000_000, cachedInputMicroUsdPerMTok: 0, outputMicroUsdPerMTok: 0 }),
    ).toBe(0);
  });
});

describe('cache write pricing', () => {
  it('bills cache writes at the write price, reads at the read price, the rest at the input price', () => {
    // gpt-6.2-sol: input 2, cached 0.10, 30-minute write 2.50 USD per million tokens.
    const pricing = {
      inputMicroUsdPerMTok: 2_000_000,
      cachedInputMicroUsdPerMTok: 100_000,
      cacheWriteMicroUsdPerMTok: 2_500_000,
      outputMicroUsdPerMTok: 10_000_000,
    };
    // 10k input: 6k read, 3k written, 1k regular. 1000 × 2 + 6000 × 0.1 + 3000 × 2.5 = 10_100 micro-USD.
    const usage = {
      inputTokens: 10_000,
      cachedInputTokens: 6_000,
      cacheWriteInputTokens: 3_000,
      outputTokens: 0,
      reasoningTokens: 0,
      estimated: false,
    };
    expect(costMicroUsd(usage, pricing)).toBe(10_100);
    // Without a write price, writes cost regular input: 1000 × 2 + 6000 × 0.1 + 3000 × 2 = 8_600.
    expect(costMicroUsd(usage, { ...pricing, cacheWriteMicroUsdPerMTok: undefined })).toBe(8_600);
  });

  it('never counts more read and written tokens than input tokens', () => {
    const odd = {
      inputTokens: 100,
      cachedInputTokens: 60,
      cacheWriteInputTokens: 500,
      outputTokens: 0,
      reasoningTokens: 0,
      estimated: false,
    };
    // 60 read at 0, the 40 left written at 2: the 500 written cannot exceed what is left.
    const pricing = {
      inputMicroUsdPerMTok: 1_000_000,
      cachedInputMicroUsdPerMTok: 0,
      cacheWriteMicroUsdPerMTok: 2_000_000,
      outputMicroUsdPerMTok: 0,
    };
    expect(costMicroUsd(odd, pricing)).toBe(80);
  });
});
