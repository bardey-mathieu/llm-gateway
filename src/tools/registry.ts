import type { ToolSpec } from '../domain/messages.js';
import type { Tool } from './types.js';

export class ToolRegistry {
  private readonly tools: ReadonlyMap<string, Tool>;

  constructor(tools: readonly Tool[]) {
    const map = new Map<string, Tool>();
    for (const tool of tools) {
      if (map.has(tool.spec.name)) throw new Error(`duplicate tool ${tool.spec.name}`);
      map.set(tool.spec.name, tool);
    }
    this.tools = map;
  }

  specs(): ToolSpec[] {
    return [...this.tools.values()].map((tool) => tool.spec);
  }

  get(name: string): Tool | undefined {
    return this.tools.get(name);
  }
}
