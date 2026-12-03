import { describe, expect, it } from 'vitest';
import type { CatalogInput } from '../src/registry/catalog.js';
import { ModelRegistry } from '../src/registry/registry.js';
import { fakeClock } from './helpers.js';

const model = (fallbacks: string[] = []) => ({
  provider: 'p',
  providerModel: 'upstream',
  pricing: { inputMicroUsdPerMTok: 1, outputMicroUsdPerMTok: 1 },
  maxOutputTokens: 100,
  fallbacks,
});

function catalog(input: Partial<CatalogInput> = {}): CatalogInput {
  return { providers: { p: { kind: 'fake' } }, models: { a: model(), b: model(), c: model() }, ...input };
}

describe('ModelRegistry', () => {
  it('resolves permanent aliases transitively', () => {
    const registry = ModelRegistry.fromInput(
      catalog({ aliases: { permanent: { old: 'older', older: 'a' }, scheduled: [] } }),
      fakeClock().clock,
    );
    expect(registry.resolve('old')?.id).toBe('a');
    expect(registry.resolve('a')?.id).toBe('a');
    expect(registry.resolve('nope')).toBeUndefined();
  });

  it('switches scheduled aliases at their instant, without a restart', () => {
    const time = fakeClock(Date.parse('2026-12-31T23:59:59Z'));
    const registry = ModelRegistry.fromInput(
      catalog({
        aliases: {
          permanent: { default: 'a' },
          scheduled: [
            { from: 'default', to: 'b', at: '2027-01-01T00:00:00Z' },
            { from: 'default', to: 'c', at: '2027-02-01T00:00:00Z' },
            // A model can be retired on a date too: requests for it go elsewhere from then on.
            { from: 'a', to: 'c', at: '2027-03-01T00:00:00+01:00' },
          ],
        },
      }),
      time.clock,
    );
    expect(registry.resolve('default')?.id).toBe('a');
    time.set(Date.parse('2027-01-01T00:00:00Z'));
    expect(registry.resolve('default')?.id).toBe('b');
    time.set(Date.parse('2027-02-15T00:00:00Z'));
    expect(registry.resolve('default')?.id).toBe('c');
    expect(registry.resolve('a')?.id).toBe('a');
    time.set(Date.parse('2027-02-28T23:00:00Z'));
    expect(registry.resolve('a')?.id).toBe('c');
  });

  it('builds the failover chain from the resolved model, without duplicates', () => {
    const registry = ModelRegistry.fromInput(
      catalog({
        models: { a: model(['alias-b', 'b', 'c']), b: model(), c: model() },
        aliases: { permanent: { 'alias-b': 'b' }, scheduled: [] },
      }),
      fakeClock().clock,
    );
    expect(registry.chain('a').map((m) => m.id)).toEqual(['a', 'b', 'c']);
    expect(registry.chain('b').map((m) => m.id)).toEqual(['b']);
    expect(registry.chain('unknown')).toEqual([]);
  });

  it('lists models and aliases', () => {
    const registry = ModelRegistry.fromInput(
      catalog({ aliases: { permanent: { z: 'a' }, scheduled: [{ from: 'z', to: 'b', at: '2030-01-01T00:00:00Z' }] } }),
      fakeClock().clock,
    );
    expect(registry.publicIds()).toEqual(['a', 'b', 'c', 'z']);
  });

  it.each([
    ['an alias cycle', { aliases: { permanent: { x: 'y', y: 'x' }, scheduled: [] } }, 'alias cycle: x -> y -> x'],
    [
      'a cycle through a scheduled switch',
      { aliases: { permanent: { x: 'a' }, scheduled: [{ from: 'a', to: 'x', at: '2030-01-01T00:00:00Z' }] } },
      'alias cycle',
    ],
    [
      'an unknown alias target',
      { aliases: { permanent: { x: 'ghost' }, scheduled: [] } },
      'alias x: unknown target ghost',
    ],
    [
      'a permanent alias shadowing a model',
      { aliases: { permanent: { a: 'b' }, scheduled: [] } },
      'permanent alias a shadows a model',
    ],
    [
      'a scheduled alias that resolves to nothing before its date',
      { aliases: { permanent: {}, scheduled: [{ from: 'new', to: 'a', at: '2030-01-01T00:00:00Z' }] } },
      'scheduled alias new: does not resolve before its first switch',
    ],
    ['an unknown fallback', { models: { a: model(['ghost']) } }, 'model a: unknown fallback ghost'],
    [
      'an unknown provider',
      { models: { a: { ...model(), provider: 'nowhere' } } },
      'model a: unknown provider nowhere',
    ],
  ])('rejects %s at startup', (_name, input, message) => {
    expect(() => ModelRegistry.fromInput(catalog(input as Partial<CatalogInput>), fakeClock().clock)).toThrow(message);
  });

  it('rejects float prices', () => {
    const bad = catalog({
      models: { a: { ...model(), pricing: { inputMicroUsdPerMTok: 0.15, outputMicroUsdPerMTok: 1 } } },
    });
    expect(() => ModelRegistry.fromInput(bad, fakeClock().clock)).toThrow();
  });
});

describe('catalog price bounds', () => {
  it('rejects a price above 1,000 USD per million tokens (a mis-scaled unit)', () => {
    const bad = catalog({
      models: { a: { ...model(), pricing: { inputMicroUsdPerMTok: 3e12, outputMicroUsdPerMTok: 1 } } },
    });
    expect(() => ModelRegistry.fromInput(bad, fakeClock().clock)).toThrow();
  });
});
