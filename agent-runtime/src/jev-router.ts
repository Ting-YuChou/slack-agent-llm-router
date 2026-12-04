import type { AgentProvider, AgentReasoningEffort } from "./agent-model.js";

export type JevMode = "off" | "shadow" | "on";
export interface RouteDecision {
  modelRef: string;
  effort: AgentReasoningEffort;
  source: string;
  label?: string;
  probability?: number;
  recommendedModelRef?: string;
  recommendedEffort?: AgentReasoningEffort;
  jevLatencyMs?: number;
  jevCostUsd?: number;
  jevRequestId?: string;
  reason?: string;
}

type Route = Pick<RouteDecision, "modelRef" | "effort">;
/** The route for each confident label, and for everything Jev is unsure about. */
interface RouteTable { read_only: Route; small_patch: Route; complex: Route; fallback: Route }

const ROUTES = {
  openai: {
    read_only: { modelRef: "openai/gpt-5.6-luna", effort: "low" },
    small_patch: { modelRef: "openai/gpt-5.6-luna", effort: "medium" },
    complex: { modelRef: "openai/gpt-5.6-sol", effort: "high" },
    fallback: { modelRef: "openai/gpt-5.6-luna", effort: "max" },
  },
  anthropic: {
    read_only: { modelRef: "anthropic/claude-sonnet-5-5", effort: "low" },
    small_patch: { modelRef: "anthropic/claude-sonnet-5-5", effort: "high" },
    complex: { modelRef: "anthropic/claude-opus-5-5", effort: "high" },
    fallback: { modelRef: "anthropic/claude-opus-5-5", effort: "medium" },
  },
} as const satisfies Partial<Record<AgentProvider, RouteTable>>;

export type RouteProvider = keyof typeof ROUTES;
export const ROUTE_PROVIDERS = Object.keys(ROUTES) as RouteProvider[];

export function routesFor(provider: RouteProvider): Route[] {
  return Object.values(ROUTES[provider]);
}

/** Reads PI_AGENT_ROUTE_PROVIDER: whose models unpinned runs use. An explicit choice must be reachable. */
export function parseRouteProvider(value: string | undefined, configured: Iterable<string>): RouteProvider {
  const provider = value?.trim();
  if (!provider) return "openai";
  if (!ROUTE_PROVIDERS.includes(provider as RouteProvider)) throw new Error("PI_AGENT_ROUTE_PROVIDER must be openai or anthropic");
  if (![...configured].includes(provider)) throw new Error(`PI_AGENT_ROUTE_PROVIDER ${provider} is not a configured provider`);
  return provider as RouteProvider;
}

export class JevRouter {
  constructor(private readonly options: { mode: JevMode; provider?: RouteProvider; apiKey?: string; fetchFn?: typeof fetch; timeoutMs?: number; admit?: (id: string, text: string) => { settle(cost: number | null): void } }) {
    if (options.mode !== "off" && !options.apiKey) throw new Error("OPENROUTER_API_KEY is required when Jev is enabled");
  }

  async route(routingText?: string, workflowId?: string): Promise<RouteDecision> {
    const routes: RouteTable = ROUTES[this.options.provider ?? "openai"];
    const fallback: RouteDecision = { ...routes.fallback, source: "fallback" };
    if (this.options.mode === "off") return { ...fallback, source: "off" };
    const text = routingText?.trim();
    if (!text || text.length > 4_000) return { ...fallback, reason: "missing_or_oversized_text" };
    const started = performance.now();
    let ticket: { settle(cost: number | null): void } | undefined;
    try {
      if (workflowId) ticket = this.options.admit?.(workflowId, text);
    } catch { return { ...fallback, reason: "jev_budget_admission_rejected" }; }
    try {
      const response = await (this.options.fetchFn ?? fetch)("https://openrouter.ai/api/alpha/decisions", {
        method: "POST",
        headers: { authorization: `Bearer ${this.options.apiKey}`, "content-type": "application/json" },
        body: JSON.stringify({
          model: "typesafe/jev-1.13",
          state: text,
          questions: { task: {
            type: "choice",
            instructions: "Classify the coding agent's current task by the work it requests. Use unclear if scope is uncertain.",
            criteria: {
              read_only: "Answer, inspect, explain, or review without modifying files.",
              small_patch: "One clearly scoped local fix with a known acceptance check, usually one file.",
              complex: "Multi-file design, refactor, migration, or difficult debugging needing stronger reasoning.",
              unclear: "The requested work or scope is ambiguous, or the task mixes categories.",
            },
          } },
        }),
        signal: AbortSignal.timeout(this.options.timeoutMs ?? 1_500),
      });
      if (!response.ok) throw new Error("jev_http_error");
      const body: unknown = await response.json();
      if (!isRecord(body) || !isRecord(body.answers) || !isRecord(body.answers.task)) throw new Error("jev_invalid_response");
      const cost = isRecord(body.usage) && typeof body.usage.cost === "number" && Number.isFinite(body.usage.cost) && body.usage.cost >= 0 ? body.usage.cost : null;
      ticket?.settle(cost);
      const answer = body.answers.task;
      const label = answer.choice;
      const probabilities = answer.probabilities;
      if (answer.type !== "choice" || typeof label !== "string" || !isRecord(probabilities) ||
          !["read_only", "small_patch", "complex", "unclear"].includes(label) ||
          typeof probabilities[label] !== "number" || probabilities[label] < 0 || probabilities[label] > 1) {
        throw new Error("jev_invalid_response");
      }
      const probability = probabilities[label];
      const recommended = probability >= 0.9 ? routeFor(routes, label) : fallback;
      const metadata: RouteDecision = {
        ...(this.options.mode === "on" ? recommended : fallback),
        source: this.options.mode === "shadow" ? "shadow" : probability >= 0.9 && label !== "unclear" ? "jev" : "fallback",
        label,
        probability,
        recommendedModelRef: recommended.modelRef,
        recommendedEffort: recommended.effort,
        jevLatencyMs: Math.round(performance.now() - started),
        ...(typeof body.id === "string" ? { jevRequestId: body.id } : {}),
        ...(cost !== null ? { jevCostUsd: cost } : {}),
      };
      return metadata;
    } catch (error) {
      return { ...fallback, jevLatencyMs: Math.round(performance.now() - started), reason: error instanceof Error && error.name === "TimeoutError" ? "timeout" : "unavailable_or_invalid" };
    }
  }
}

function routeFor(routes: RouteTable, label: string): RouteDecision {
  if (label === "read_only" || label === "small_patch" || label === "complex") return { ...routes[label], source: "jev" };
  return { ...routes.fallback, source: "fallback" };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
