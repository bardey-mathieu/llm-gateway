import { existsSync } from 'node:fs';
import { defineConfig } from 'vitest/config';

// Integration tests: the real HTTP server and the real provider SDKs, pointed at local fake
// upstream servers that speak each provider's wire format. No database, no internet access.
// The optional .env file is loaded here; variables already set in the environment (CI) win.
if (existsSync('.env')) process.loadEnvFile('.env');

export default defineConfig({
  test: {
    include: ['test/**/*.int.test.ts'],
    // Each file starts servers on ephemeral ports; running them one by one keeps logs readable.
    fileParallelism: false,
    testTimeout: 15_000,
  },
});
