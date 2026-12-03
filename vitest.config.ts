import { defineConfig } from 'vitest/config';

// Unit tests: no network, no real provider. Everything runs against in-memory fakes.
export default defineConfig({
  test: {
    include: ['test/**/*.test.ts'],
    exclude: ['test/**/*.int.test.ts', 'test/**/*.smoke.test.ts'],
  },
});
