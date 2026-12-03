import { describe, expect, it } from 'vitest';
import { loadConfig } from '../src/config.js';
import { loadCatalog } from '../src/registry/catalog.js';
import { ModelRegistry } from '../src/registry/registry.js';
import { fakeClock } from './helpers.js';

const HASH = 'a'.repeat(64);

describe('loadConfig', () => {
  it('applies defaults and parses API keys', () => {
    const config = loadConfig({ API_KEYS: `team-a:${HASH}, team-b:${'b'.repeat(64)}`, OPENAI_API_KEY: 'sk-x' });
    expect(config.PORT).toBe(8080);
    expect(config.MAX_ATTEMPTS_PER_MODEL).toBe(2);
    expect(config.API_KEYS).toEqual([
      { id: 'team-a', sha256: HASH },
      { id: 'team-b', sha256: 'b'.repeat(64) },
    ]);
    expect(config.secret('OPENAI_API_KEY')).toBe('sk-x');
    expect(config.secret('MISSING')).toBeUndefined();
  });

  it('rejects malformed key entries and invalid numbers', () => {
    expect(() => loadConfig({ API_KEYS: 'team-a:not-a-hash' })).toThrow('each entry must be');
    expect(() => loadConfig({})).toThrow('API_KEYS');
    expect(() => loadConfig({ API_KEYS: `a:${HASH}`, PORT: 'eighty' })).toThrow('PORT');
  });
});

describe('shipped catalogs', () => {
  it.each(['config/models.json', 'config/models.example.json'])('%s is valid', async (path) => {
    const catalog = await loadCatalog(path);
    const registry = new ModelRegistry(catalog, fakeClock().clock);
    expect(registry.publicIds().length).toBeGreaterThan(0);
  });
});

describe('configuration and catalog validation details', () => {
  it('rejects a maximum backoff below the base backoff', () => {
    expect(() => loadConfig({ API_KEYS: `a:${HASH}`, BACKOFF_BASE_MS: '500', BACKOFF_MAX_MS: '100' })).toThrow(
      'BACKOFF_MAX_MS must be at least BACKOFF_BASE_MS',
    );
  });

  it('does not accept inherited object keys as provider names', () => {
    const input = {
      providers: { p: { kind: 'fake' as const } },
      models: {
        a: {
          provider: 'toString',
          providerModel: 'x',
          pricing: { inputMicroUsdPerMTok: 1, outputMicroUsdPerMTok: 1 },
          maxOutputTokens: 1,
        },
      },
    };
    expect(() => ModelRegistry.fromInput(input, fakeClock().clock)).toThrow('unknown provider toString');
  });
});
