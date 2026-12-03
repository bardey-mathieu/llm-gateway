import { z } from 'zod';
import { type Tool, ToolInputError } from './types.js';

export interface SearchHit {
  url: string;
  title: string;
  snippet: string;
}

/** Search provider port. The repository ships a deterministic fake; plug a real API behind it. */
export interface SearchBackend {
  search(query: string, signal: AbortSignal): Promise<SearchHit[]>;
}

const argsSchema = z.object({ query: z.string().trim().min(1).max(300) });

export function createWebSearchTool(backend: SearchBackend, maxResults = 5): Tool {
  return {
    spec: {
      name: 'web_search',
      description:
        'Search the web for recent or factual information. Each result has a [n] marker: cite sources with that marker.',
      parameters: {
        type: 'object',
        properties: { query: { type: 'string', description: 'Search query', minLength: 1, maxLength: 300 } },
        required: ['query'],
        additionalProperties: false,
      },
    },
    async execute(args, { signal, citations }) {
      const parsed = argsSchema.safeParse(args);
      if (!parsed.success) throw new ToolInputError('expected {"query": "<1 to 300 characters>"}');
      const hits = (await backend.search(parsed.data.query, signal)).slice(0, maxResults);
      if (hits.length === 0) return { content: 'No results.', citations: [] };
      const cited = hits.map((hit) => ({ hit, citation: citations.add(hit.url, hit.title) }));
      return {
        content: cited
          .map(({ hit, citation }) => `[${citation.n}] ${hit.title} (${hit.url})\n${hit.snippet}`)
          .join('\n\n'),
        citations: cited.map(({ citation }) => citation),
      };
    },
  };
}

/**
 * Deterministic results for the demo and the tests: one page per query, plus one page shared by
 * every query (to show that a source found twice keeps its number).
 */
export const fakeSearchBackend: SearchBackend = {
  async search(query) {
    const slug = encodeURIComponent(query.toLowerCase().replace(/\s+/g, '-'));
    return [
      {
        url: `https://example.org/articles/${slug}`,
        title: `About ${query}`,
        snippet: `A short article about ${query}.`,
      },
      { url: 'https://example.com/reference', title: 'General reference', snippet: 'A page every query finds.' },
    ];
  },
};
