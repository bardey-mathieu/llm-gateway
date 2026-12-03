import type { Clock } from '../clock.js';
import type { Pricing } from '../domain/usage.js';
import { type Catalog, type CatalogInput, catalogSchema } from './catalog.js';

export interface ModelDefinition {
  /** Gateway id, as requested by clients. */
  id: string;
  provider: string;
  providerModel: string;
  pricing: Pricing;
  maxOutputTokens: number;
  tools: boolean;
  replayContinuation: boolean;
  extraParams: Record<string, unknown>;
  fallbacks: string[];
  firstEventTimeoutMs?: number | undefined;
}

interface ScheduledSwitch {
  to: string;
  at: number;
}

/**
 * Model catalog with two kinds of aliases:
 * - permanent: a retired id keeps working and points to its replacement;
 * - scheduled: from a given UTC instant, an id (alias or model) resolves to another model.
 *
 * Aliases are resolved on every lookup, not once at startup: an instance that runs for weeks
 * switches at the planned instant without a restart. The catalog is validated when the registry
 * is built, so a bad alias fails the deployment instead of the first request that uses it.
 */
export class ModelRegistry {
  private readonly models: ReadonlyMap<string, ModelDefinition>;
  private readonly permanent: ReadonlyMap<string, string>;
  /** Per source id, switches sorted by instant, latest first. */
  private readonly scheduled: ReadonlyMap<string, readonly ScheduledSwitch[]>;

  constructor(
    catalog: Catalog,
    private readonly clock: Clock,
  ) {
    this.models = new Map(Object.entries(catalog.models).map(([id, model]) => [id, { id, ...model }]));
    this.permanent = new Map(Object.entries(catalog.aliases.permanent));

    const scheduled = new Map<string, ScheduledSwitch[]>();
    for (const entry of catalog.aliases.scheduled) {
      const list = scheduled.get(entry.from) ?? [];
      list.push({ to: entry.to, at: Date.parse(entry.at) });
      scheduled.set(entry.from, list);
    }
    for (const list of scheduled.values()) list.sort((a, b) => b.at - a.at);
    this.scheduled = scheduled;

    this.validate(catalog);
  }

  /** Builds a registry from an unparsed catalog object (tests, programmatic setups). */
  static fromInput(input: CatalogInput, clock: Clock): ModelRegistry {
    return new ModelRegistry(catalogSchema.parse(input), clock);
  }

  /** The model an id or alias points to right now, or undefined if it is unknown. */
  resolve(idOrAlias: string): ModelDefinition | undefined {
    let current = idOrAlias;
    // Validation rejects cycles, so the walk is bounded by the number of nodes; the guard only
    // protects against a future change that would skip validation.
    for (let hops = 0; hops <= this.permanent.size + this.scheduled.size; hops++) {
      const next = this.dueSwitch(current) ?? this.permanent.get(current);
      if (next === undefined) return this.models.get(current);
      current = next;
    }
    throw new Error(`alias cycle while resolving ${idOrAlias}`);
  }

  /**
   * Requested model first, then its fallbacks, each resolved now, without duplicates (two
   * fallbacks may resolve to the same model after a scheduled switch).
   */
  chain(idOrAlias: string): ModelDefinition[] {
    const first = this.resolve(idOrAlias);
    if (!first) return [];
    const chain = [first];
    for (const fallback of first.fallbacks) {
      const model = this.resolve(fallback);
      if (model && !chain.some((m) => m.id === model.id)) chain.push(model);
    }
    return chain;
  }

  /** Ids a client may request: models and aliases. */
  publicIds(): string[] {
    return [...new Set([...this.models.keys(), ...this.permanent.keys(), ...this.scheduled.keys()])].sort();
  }

  private dueSwitch(id: string): string | undefined {
    const now = this.clock.now();
    return this.scheduled.get(id)?.find((entry) => entry.at <= now)?.to;
  }

  private validate(catalog: Catalog): void {
    const problems: string[] = [];
    const isNode = (id: string) => this.models.has(id) || this.permanent.has(id) || this.scheduled.has(id);

    for (const model of this.models.values()) {
      if (!Object.hasOwn(catalog.providers, model.provider))
        problems.push(`model ${model.id}: unknown provider ${model.provider}`);
      for (const fallback of model.fallbacks) {
        if (!isNode(fallback)) problems.push(`model ${model.id}: unknown fallback ${fallback}`);
      }
    }
    for (const [from, to] of this.permanent) {
      // A permanent alias named like a model would make that model unreachable.
      if (this.models.has(from)) problems.push(`permanent alias ${from} shadows a model`);
      if (!isNode(to)) problems.push(`alias ${from}: unknown target ${to}`);
    }
    for (const [from, switches] of this.scheduled) {
      for (const { to } of switches) if (!isNode(to)) problems.push(`scheduled alias ${from}: unknown target ${to}`);
      // Before its first switch, the id must already resolve to something.
      if (!this.models.has(from) && !this.permanent.has(from)) {
        problems.push(`scheduled alias ${from}: does not resolve before its first switch`);
      }
    }
    const cycle = this.findCycle();
    if (cycle) problems.push(`alias cycle: ${cycle.join(' -> ')}`);

    if (problems.length > 0) throw new Error(`invalid model catalog:\n- ${problems.join('\n- ')}`);
  }

  /**
   * Cycle search on the union of every alias edge, whatever its date. This rejects a few catalogs
   * that would never loop at a given instant, which is fine: such a catalog is a mistake anyway.
   */
  private findCycle(): string[] | undefined {
    const edges = new Map<string, string[]>();
    const addEdge = (from: string, to: string) => edges.set(from, [...(edges.get(from) ?? []), to]);
    for (const [from, to] of this.permanent) addEdge(from, to);
    for (const [from, switches] of this.scheduled) for (const { to } of switches) addEdge(from, to);

    const state = new Map<string, 'visiting' | 'done'>();
    const visit = (node: string, path: string[]): string[] | undefined => {
      if (state.get(node) === 'visiting') return [...path.slice(path.indexOf(node)), node];
      if (state.get(node) === 'done') return undefined;
      state.set(node, 'visiting');
      for (const next of edges.get(node) ?? []) {
        const cycle = visit(next, [...path, node]);
        if (cycle) return cycle;
      }
      state.set(node, 'done');
      return undefined;
    };
    for (const node of edges.keys()) {
      const cycle = visit(node, []);
      if (cycle) return cycle;
    }
    return undefined;
  }
}
