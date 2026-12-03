import type { Catalog } from '../registry/catalog.js';
import { createAnthropicAdapter } from './anthropic.js';
import { createDemoAdapter } from './fake.js';
import { createGoogleAdapter } from './google.js';
import { createOpenAICompatibleAdapter } from './openai-compatible.js';
import { createOpenAIResponsesAdapter } from './openai-responses.js';
import type { ProviderAdapter } from './types.js';

/**
 * One adapter per provider declared in the catalog. A missing API key fails startup: discovering
 * it on the first request would turn a configuration mistake into user-facing errors.
 */
export function createAdapters(
  providers: Catalog['providers'],
  secret: (name: string) => string | undefined,
): Map<string, ProviderAdapter> {
  const adapters = new Map<string, ProviderAdapter>();
  for (const [name, config] of Object.entries(providers)) {
    if (config.kind === 'fake') {
      adapters.set(name, createDemoAdapter(name));
      continue;
    }
    const apiKey = secret(config.apiKeyEnv);
    if (!apiKey) throw new Error(`provider ${name}: environment variable ${config.apiKeyEnv} is not set`);
    const common = { provider: name, apiKey, baseUrl: config.baseUrl };
    switch (config.kind) {
      case 'openai-compatible':
        adapters.set(name, createOpenAICompatibleAdapter({ ...common, maxTokensField: config.maxTokensField }));
        break;
      case 'openai-responses':
        adapters.set(name, createOpenAIResponsesAdapter(common));
        break;
      case 'anthropic':
        adapters.set(name, createAnthropicAdapter(common));
        break;
      case 'google':
        adapters.set(name, createGoogleAdapter(common));
        break;
    }
  }
  return adapters;
}
