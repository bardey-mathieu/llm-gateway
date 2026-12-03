import type { Citation } from '../domain/events.js';

/**
 * Request-wide source numbering. The model sees "[3]" in a tool result and writes "[3]" in its
 * answer; if two searches in two tool turns return the same page, it must keep the same number,
 * and a new page must not reuse a number already shown. Numbers are therefore allocated per
 * request, deduplicated by URL (ignoring the fragment, which points into the same document).
 */
export class CitationRegistry {
  private readonly byUrl = new Map<string, Citation>();

  add(url: string, title: string): Citation {
    const key = normalizeUrl(url);
    const existing = this.byUrl.get(key);
    if (existing) return existing;
    const citation: Citation = { n: this.byUrl.size + 1, url, title };
    this.byUrl.set(key, citation);
    return citation;
  }

  all(): Citation[] {
    return [...this.byUrl.values()];
  }
}

function normalizeUrl(url: string): string {
  try {
    const parsed = new URL(url);
    parsed.hash = '';
    return parsed.href;
  } catch {
    return url;
  }
}
