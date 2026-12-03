import { existsSync } from 'node:fs';
import { defineConfig } from 'vitest/config';

// Smoke tests: the real gateway against the real providers, over the internet, with real API keys.
// Never run in CI: they cost money and depend on third parties. A provider whose key is not set
// is skipped. The optional .env file is loaded here; variables already set in the shell win.
if (existsSync('.env')) process.loadEnvFile('.env');

export default defineConfig({
  test: {
    include: ['test/**/*.smoke.test.ts'],
    fileParallelism: false,
    // Reasoning models may think for a while before the first token.
    testTimeout: 180_000,
  },
});
