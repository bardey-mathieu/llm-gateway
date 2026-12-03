import { createHash, timingSafeEqual } from 'node:crypto';

export interface ApiKeyEntry {
  /** Public identifier, used in logs, rate limiting and usage records. Never the key itself. */
  id: string;
  /** SHA-256 of the key, hex. The gateway never stores keys in clear. */
  sha256: string;
}

/**
 * Static API keys. Presented keys are hashed, then compared with every stored digest in constant
 * time, without stopping at the first match: the response time says nothing about which key, or
 * which prefix of a key, is close.
 */
export class ApiKeyAuth {
  private readonly entries: ReadonlyArray<{ id: string; digest: Buffer }>;

  constructor(entries: readonly ApiKeyEntry[]) {
    this.entries = entries.map((entry) => ({ id: entry.id, digest: Buffer.from(entry.sha256, 'hex') }));
  }

  /** Key id for a valid `Authorization: Bearer <key>` header, otherwise undefined. */
  authenticate(header: string | undefined): string | undefined {
    // The scheme name is case-insensitive (RFC 7235); the key itself is not.
    const match = /^Bearer (\S+)$/i.exec(header ?? '');
    if (!match?.[1]) return undefined;
    const digest = sha256(match[1]);
    let found: string | undefined;
    for (const entry of this.entries) {
      if (timingSafeEqual(entry.digest, digest) && found === undefined) found = entry.id;
    }
    return found;
  }
}

export function sha256(value: string): Buffer {
  return createHash('sha256').update(value, 'utf8').digest();
}
