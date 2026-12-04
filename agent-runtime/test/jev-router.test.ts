import assert from "node:assert/strict";
import { test } from "node:test";

import { resolveAgentModel, supportsAgentEffort } from "../src/agent-model.js";
import { JevRouter, parseRouteProvider, ROUTE_PROVIDERS, routesFor } from "../src/jev-router.js";

function decision(choice: string, probability: number) {
  return new Response(JSON.stringify({
    id: "dec-1",
    answers: { task: { type: "choice", choice, probabilities: { [choice]: probability }, confidence: probability } },
    usage: { cost: 0.00002 },
  }), { status: 200 });
}

test("high confidence complex task selects Sol high with only current task sent to OpenRouter", async () => {
  let sent: Record<string, unknown> = {};
  const router = new JevRouter({ mode: "on", apiKey: "test-key", fetchFn: async (_url, init) => {
    sent = JSON.parse(String(init?.body));
    return decision("complex", 0.94);
  } });
  const result = await router.route("Refactor the cache contract across services");
  assert.equal(result.modelRef, "openai/gpt-5.6-sol");
  assert.equal(result.effort, "high");
  assert.equal(result.label, "complex");
  assert.equal(sent.state, "Refactor the cache contract across services");
  assert.equal(sent.model, "typesafe/jev-1.13");
});

test("high confidence routing table selects the configured model and effort", async () => {
  const cases = [
    { label: "read_only", modelRef: "openai/gpt-5.6-luna", effort: "low" },
    { label: "small_patch", modelRef: "openai/gpt-5.6-luna", effort: "medium" },
    { label: "complex", modelRef: "openai/gpt-5.6-sol", effort: "high" },
    { label: "unclear", modelRef: "openai/gpt-5.6-luna", effort: "max" },
  ];
  for (const expected of cases) {
    const router = new JevRouter({ mode: "on", apiKey: "key", fetchFn: async () => decision(expected.label, 0.95) });
    const result = await router.route("current task");
    assert.equal(result.modelRef, expected.modelRef, expected.label);
    assert.equal(result.effort, expected.effort, expected.label);
  }
});

test("low confidence and unavailable Jev preserve Luna max", async () => {
  const low = new JevRouter({ mode: "on", apiKey: "key", fetchFn: async () => decision("complex", 0.89) });
  const unavailable = new JevRouter({ mode: "on", apiKey: "key", fetchFn: async () => { throw new Error("network failed"); } });
  assert.deepEqual((await low.route("Complex task")).modelRef, "openai/gpt-5.6-luna");
  assert.equal((await low.route("Complex task")).effort, "max");
  assert.equal((await low.route("Complex task")).source, "fallback");
  assert.equal((await unavailable.route("Complex task")).modelRef, "openai/gpt-5.6-luna");
});

test("Jev timeout falls back without retrying", { timeout: 5_000 }, async t => {
  // Mock fetch has no socket; keep the loop alive for AbortSignal.timeout on Node 22.
  const keepAlive = setInterval(() => {}, 1_000);
  t.after(() => clearInterval(keepAlive));
  let calls = 0;
  const router = new JevRouter({ mode: "on", apiKey: "key", timeoutMs: 5, fetchFn: async (_url, init) => {
    calls++;
    await new Promise((_resolve, reject) => init?.signal?.addEventListener("abort", () => reject(new DOMException("timed out", "TimeoutError"))));
    return decision("complex", 1);
  } });
  const result = await router.route("Complex task");
  assert.equal(result.effort, "max");
  assert.equal(result.reason, "timeout");
  assert.equal(calls, 1);
});

test("shadow records the recommendation without changing execution", async () => {
  const router = new JevRouter({ mode: "shadow", apiKey: "key", fetchFn: async () => decision("read_only", 0.98) });
  const result = await router.route("Find the entrypoint");
  assert.equal(result.modelRef, "openai/gpt-5.6-luna");
  assert.equal(result.effort, "max");
  assert.equal(result.recommendedEffort, "low");
});

test("missing or oversized routing text never calls OpenRouter", async () => {
  let calls = 0;
  const router = new JevRouter({ mode: "on", apiKey: "key", fetchFn: async () => { calls++; return decision("complex", 1); } });
  assert.equal((await router.route(undefined)).effort, "max");
  assert.equal((await router.route("x".repeat(4001))).effort, "max");
  assert.equal(calls, 0);
});

test("the Anthropic route table keeps every decision on Claude", async () => {
  const cases = [
    { label: "read_only", modelRef: "anthropic/claude-sonnet-5-5", effort: "low", source: "jev" },
    { label: "small_patch", modelRef: "anthropic/claude-sonnet-5-5", effort: "high", source: "jev" },
    { label: "complex", modelRef: "anthropic/claude-opus-5-5", effort: "high", source: "jev" },
    { label: "unclear", modelRef: "anthropic/claude-opus-5-5", effort: "medium", source: "fallback" },
  ];
  for (const expected of cases) {
    const router = new JevRouter({ mode: "on", provider: "anthropic", apiKey: "key", fetchFn: async () => decision(expected.label, 0.95) });
    const result = await router.route("current task");
    assert.equal(result.modelRef, expected.modelRef, expected.label);
    assert.equal(result.effort, expected.effort, expected.label);
    assert.equal(result.source, expected.source, expected.label);
  }
});

test("the Anthropic route table falls back to Claude when Jev is off, unsure, down or only observed", async () => {
  const claude = { provider: "anthropic", apiKey: "key" } as const;
  const results = await Promise.all([
    new JevRouter({ mode: "off", provider: "anthropic" }).route("task"),
    new JevRouter({ ...claude, mode: "on", fetchFn: async () => decision("complex", 0.89) }).route("task"),
    new JevRouter({ ...claude, mode: "on", fetchFn: async () => { throw new Error("network failed"); } }).route("task"),
    new JevRouter({ ...claude, mode: "shadow", fetchFn: async () => decision("complex", 0.98) }).route("task"),
  ]);
  assert.deepEqual(results.map(({ modelRef, effort, source }) => ({ modelRef, effort, source })), [
    { modelRef: "anthropic/claude-opus-5-5", effort: "medium", source: "off" },
    { modelRef: "anthropic/claude-opus-5-5", effort: "medium", source: "fallback" },
    { modelRef: "anthropic/claude-opus-5-5", effort: "medium", source: "fallback" },
    { modelRef: "anthropic/claude-opus-5-5", effort: "medium", source: "shadow" },
  ]);
  assert.equal(results[3]?.recommendedModelRef, "anthropic/claude-opus-5-5");
  assert.equal(results[3]?.recommendedEffort, "high");
});

test("every routed model and effort is in the catalog", () => {
  for (const provider of ROUTE_PROVIDERS) {
    for (const { modelRef, effort } of routesFor(provider)) {
      const model = resolveAgentModel(modelRef);
      assert.equal(model.provider, provider);
      assert.equal(supportsAgentEffort(model, effort), true, `${modelRef} ${effort}`);
    }
  }
});

test("the route provider defaults to OpenAI and must be known and configured", () => {
  assert.equal(parseRouteProvider(undefined, ["openai"]), "openai");
  assert.equal(parseRouteProvider("", ["openai"]), "openai");
  assert.equal(parseRouteProvider("anthropic", ["openai", "anthropic"]), "anthropic");
  assert.throws(() => parseRouteProvider("anthropic", ["openai"]), /PI_AGENT_ROUTE_PROVIDER anthropic is not a configured provider/);
  assert.throws(() => parseRouteProvider("opencode-go", ["openai", "opencode-go"]), /PI_AGENT_ROUTE_PROVIDER must be openai or anthropic/);
  // Existing deployments without OpenAI keep starting; only an explicit choice is checked.
  assert.equal(parseRouteProvider(undefined, ["anthropic"]), "openai");
});
