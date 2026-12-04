import assert from "node:assert/strict";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";

import { BudgetLedger } from "../src/budget-ledger.js";
import { HarnessError } from "../src/error-taxonomy.js";
import { publicRun } from "../src/orchestrator.js";
import { parseDefaultRunBudget, runBudgetStatus } from "../src/run-budget.js";
import { awaitUi, piTurn, runScenario, settledRecord, type Scenario } from "./support/scenario.js";

const fix = { "src/a.js": "export const a = 2;\n" };
const profile = { allowedPaths: ["src"], maxRepairs: 1 };
const weakened = { status: "failed" as const, checks: [
  { name: "baseline:oracle", status: "failed" as const, exit_code: 1 },
  { name: "candidate:oracle", status: "passed" as const, exit_code: 0 },
] };
const limitEntry = { type: "entry_appended", entry: { type: "custom", customType: "pi_agent_limit", data: { kind: "tool_calls", limit: 40 } } };

/** Harness acceptance contract. A `todo` names the Phase 1 slice that makes the scenario pass. */
const scenarios: Array<Scenario & { todo?: string }> = [
  { name: "S1 verified change commits", profile,
    attempts: [{ files: fix, records: [...piTurn("stop", "Fixed"), settledRecord] }],
    expect: { status: "completed", committed: true, verificationStatus: "passed" } },
  { name: "S2 tool limit abort never commits",
    attempts: [{ files: fix, records: [limitEntry, ...piTurn("aborted"), settledRecord] }],
    expect: { status: "failed", errorCode: "agent_tool_limit", committed: false } },
  { name: "S3 truncated output never commits",
    attempts: [{ files: fix, records: [...piTurn("length", "partial"), settledRecord] }],
    expect: { status: "failed", errorCode: "agent_output_truncated", committed: false } },
  { name: "S4 provider error never commits",
    attempts: [{ files: fix, records: [...piTurn("error", "", { errorMessage: "upstream 500" }), settledRecord] }],
    expect: { status: "failed", errorCode: "provider_error", committed: false } },
  { name: "S5 out-of-scope change is repaired with the violating files listed", profile,
    attempts: [
      { files: { ...fix, "docs/notes.md": "scratch\n" }, records: [...piTurn("stop"), settledRecord] },
      { files: { "docs/notes.md": null }, records: [...piTurn("stop"), settledRecord] },
    ],
    expect: { status: "completed", committed: true, repairPromptIncludes: ["docs/notes.md"] } },
  { name: "S6 diff limit reports its own code", profile,
    attempts: [{ files: Object.fromEntries(Array.from({ length: 51 }, (_, i) => [`src/f${i}.js`, `${i}\n`])), records: [...piTurn("stop"), settledRecord] }],
    expect: { status: "failed", errorCode: "diff_limit_exceeded", committed: false } },
  { name: "S7 no-profile change is labelled unverified",
    attempts: [{ files: fix, records: [...piTurn("stop", "Fixed"), settledRecord] }],
    expect: { status: "completed", committed: true, verificationStatus: "unverified" } },
  { name: "S8 failed verification is repaired then committed", profile, verify: ["failed", "passed"],
    attempts: [
      { files: { "src/a.js": "broken\n" }, records: [...piTurn("stop"), settledRecord] },
      { files: fix, records: [...piTurn("stop"), settledRecord] },
    ],
    expect: { status: "completed", committed: true, verificationStatus: "passed" } },
  { name: "S9 unknown grade never commits", profile, grade: ["unknown"],
    attempts: [{ files: fix, records: [...piTurn("stop"), settledRecord] }],
    expect: { status: "failed", errorCode: "verification_failed", committed: false } },
  // Offline mirror of the weakened-test variant in full-loop-docker.test.ts: the candidate's own test run passes,
  // but the baseline run restores the trusted test and fails, so neither attempt may commit.
  { name: "S20 a weakened trusted test fails both attempts and never commits", profile: { allowedPaths: ["src", "test"], maxRepairs: 1 },
    verify: [weakened, weakened],
    attempts: [
      { files: { "test/a.test.js": "process.exit(0);\n" }, records: [...piTurn("stop"), settledRecord] },
      { files: { "test/a.test.js": "process.exit(0);\n" }, records: [...piTurn("stop"), settledRecord] },
    ],
    expect: { status: "failed", errorCode: "verification_failed", committed: false } },
  { name: "S19 docker unavailable during verification names its cause", profile,
    verify: [new HarnessError("docker_unavailable", "Docker is unavailable for verification")],
    attempts: [{ files: fix, records: [...piTurn("stop"), settledRecord] }],
    expect: { status: "failed", errorCode: "quality_gate_unavailable", causeCode: "docker_unavailable", committed: false } },
];

for (const scenario of scenarios) {
  test(scenario.name, { todo: scenario.todo }, async () => {
    const { run, prompts, commits, dirty, patches } = await runScenario(scenario);
    const { expect } = scenario;
    assert.equal(run.status, expect.status, JSON.stringify(run.error));
    if (expect.errorCode) assert.equal(run.error?.code, expect.errorCode);
    if (expect.causeCode) assert.equal(run.error?.cause_code, expect.causeCode);
    assert.equal(commits, expect.committed ? 1 : 0);
    if (!expect.committed) assert.equal(dirty, "", "failed runs must leave the worktree rolled back");
    if (!expect.committed) assert.equal(patches.length, 1, "undelivered runs keep their patch");
    if (expect.verificationStatus) assert.equal(run.verification_status, expect.verificationStatus);
    assert.ok(run.harness_metrics, "terminal runs carry harness metrics");
    assert.equal(run.harness_metrics.attempts, run.attempts?.length ?? 0);
    for (const text of expect.repairPromptIncludes ?? []) assert.match(prompts[1] ?? "", new RegExp(text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")));
  });
}

test("harness: full verification results reach the repair prompt", async () => {
  const failed = { status: "failed" as const, checks: [{ name: "candidate:pytest", status: "failed" as const, exit_code: 1, failed: 3 }] };
  const { run, prompts } = await runScenario({ name: "H0 verify result", profile, verify: [failed, "passed"],
    attempts: [
      { files: { "src/a.js": "broken\n" }, records: [...piTurn("stop"), settledRecord] },
      { files: fix, records: [...piTurn("stop"), settledRecord] },
    ],
    expect: { status: "completed", committed: true } });
  assert.equal(run.status, "completed");
  assert.match(prompts[1] ?? "", /candidate:pytest/);
});

test("harness: grader steps are consumed per grader call and may throw", async () => {
  const { run, gradeCalls } = await runScenario({ name: "H0 grader error", profile, grade: [new Error("grader broke"), new Error("grader broke again")],
    attempts: [{ files: fix, records: [...piTurn("stop"), settledRecord] }],
    expect: { status: "failed", committed: false } });
  assert.equal(run.status, "failed");
  assert.equal(gradeCalls, 2);
});

test("harness: quality overrides replace scripted services", async () => {
  let archived = 0;
  const { run } = await runScenario({ name: "H0 quality override", profile, verify: ["failed", "failed"],
    quality: { archive: async () => { archived += 1; } },
    attempts: [{ files: { "src/a.js": "broken\n" }, records: [...piTurn("stop"), settledRecord] }, { files: { "src/a.js": "broken\n" }, records: [...piTurn("stop"), settledRecord] }],
    expect: { status: "failed", committed: false } });
  assert.equal(run.status, "failed");
  assert.ok(archived >= 1, "failed runs archive through the overridden service");
});

test("S14 an undelivered no-profile run keeps a read-only patch and reports only that it was retained", async () => {
  const { run, patches, dirty, commits } = await runScenario({ name: "S14 undelivered patch",
    attempts: [{ files: { ...fix, "src/new.js": "export const b = 1;\n" }, records: [limitEntry, ...piTurn("aborted"), settledRecord] }],
    expect: { status: "failed", errorCode: "agent_tool_limit", committed: false } });
  assert.equal(run.error?.code, "agent_tool_limit");
  assert.equal(commits, 0);
  assert.equal(dirty, "");
  assert.equal(patches.length, 1);
  assert.match(patches[0].content, /\+export const a = 2;/);
  assert.match(patches[0].content, /src\/new\.js/);
  assert.equal(patches[0].mode, 0o400);
  assert.equal(run.patch_artifact, patches[0].path);
  const visible = publicRun(run);
  assert.equal(visible.patch_retained, true);
  assert.equal("patch_artifact" in visible, false);
});

const unknownSubmission = (_call: number, hash: string) => ({ status: "unknown", candidate_hash: hash, criteria: [{ id: "meets_request", passed: false }], findings: [] });
const graderScenarios: Array<{ name: string; grade: NonNullable<Scenario["grade"]>; status: string; gradeCalls: number; cause?: string }> = [
  { name: "S11 a grader timeout is retried and the change commits", grade: [new HarnessError("grader_timeout", "slow"), "passed"], status: "completed", gradeCalls: 2 },
  { name: "S12 two grader timeouts fail with grader_timeout", grade: [new HarnessError("grader_timeout", "slow"), new HarnessError("grader_timeout", "slow")], status: "failed", gradeCalls: 2, cause: "grader_timeout" },
  { name: "S13 a grader that submits unknown fails once as insufficient_evidence", grade: [unknownSubmission], status: "failed", gradeCalls: 1, cause: "insufficient_evidence" },
];
for (const scenario of graderScenarios) {
  test(scenario.name, async () => {
    const { run, commits, gradeCalls } = await runScenario({ name: scenario.name, profile, grade: scenario.grade,
      attempts: [{ files: fix, records: [...piTurn("stop"), settledRecord] }],
      expect: { status: scenario.status as "completed" | "failed", committed: scenario.status === "completed" } });
    assert.equal(run.status, scenario.status, JSON.stringify(run.error));
    assert.equal(gradeCalls, scenario.gradeCalls);
    assert.equal(commits, scenario.status === "completed" ? 1 : 0);
    if (scenario.cause) {
      assert.equal(run.error?.code, "verification_failed");
      assert.equal(run.error?.cause_code, scenario.cause);
      assert.equal(run.grader_cause?.code, scenario.cause);
    }
  });
}

test("S21 policy decisions are counted on the run, not stored as events", async () => {
  const decision = (data: Record<string, unknown>) => ({ type: "entry_appended", entry: { type: "custom", customType: "pi_agent_policy", data } });
  const { run } = await runScenario({ name: "S21 policy summary",
    attempts: [{ files: fix, records: [
      decision({ tool: "bash", decision: "block", reason: "network_command", argv0: "curl" }),
      decision({ tool: "bash", decision: "block", reason: "secret_env_read", argv0: "env" }),
      decision({ tool: "write", decision: "approval", reason: "write_approval", approved: true }),
      decision({ tool: "bash", decision: "forged", reason: "x" }),
      ...piTurn("stop", "Fixed"), settledRecord,
    ] }],
    expect: { status: "completed", committed: true } });
  assert.equal(run.status, "completed");
  assert.deepEqual(run.policy_summary, { allow: 0, block: 2, approval: 1, approved: 1, by_reason: { network_command: 1, secret_env_read: 1, write_approval: 1 } });
  assert.ok(!run.events.some(event => event.type === "policy_decision"), "decisions must not grow run.events");
});

test("S10 repair prompt carries parsed failures in an untrusted block, never host paths", async () => {
  const failed = { status: "failed" as const, checks: [
    { name: "candidate:flake8", status: "failed" as const, exit_code: 1, artifact: "/var/lib/pi-agent/artifacts/run/candidate-flake8.log",
      failures: [{ file: "src/a.js", line: 1, column: 7, code: "E999", message: "unexpected token" }], excerpt: "src/a.js:1:7: E999 unexpected token" },
  ] };
  const { run, prompts } = await runScenario({ name: "S10 structured repair", profile, verify: [failed, "passed"],
    attempts: [
      { files: { "src/a.js": "broken\n" }, records: [...piTurn("stop"), settledRecord] },
      { files: fix, records: [...piTurn("stop"), settledRecord] },
    ],
    expect: { status: "completed", committed: true } });
  assert.equal(run.status, "completed");
  const repair = prompts[1] ?? "";
  assert.match(repair, /src\/a\.js:1:7 E999 unexpected token/);
  const boundary = /<<<(UNTRUSTED-[a-f0-9]+)\n/.exec(repair)?.[1];
  assert.ok(boundary, "diagnostics sit inside a random-boundary block");
  assert.ok(repair.trimEnd().endsWith(`${boundary}>>>`));
  assert.ok(!repair.includes("/var/lib/pi-agent"), "host artifact paths never reach the writer");
});

test("S18 the writer runs checks mid-attempt through the run_checks dialog", async () => {
  const checksRequest = (id: string, toolCallId: string) => ({ type: "extension_ui_request", id, method: "input", title: "pi-agent/run_checks", placeholder: JSON.stringify({ tool_call_id: toolCallId, checks: ["lint"] }) });
  const report = { status: "failed" as const, checks: [{ name: "lint", status: "failed" as const }], report: "src/a.js:1:1 E1 bad" };
  const requested: string[][] = [];
  const { run, responses } = await runScenario({ name: "S18 run_checks", profile,
    quality: {
      runChecks: async request => { requested.push(request.checks ?? []); return report; },
      writerChecks: { maxCalls: 4, checks: ["lint"], defaultChecks: ["lint"], estimateMs: () => 1000, reserveMs: 1000 },
    },
    attempts: [{ files: fix, records: [
      { type: "tool_execution_start", toolCallId: "tc1", toolName: "run_checks", args: { checks: ["lint"] } },
      checksRequest("ui-1", "tc1"), awaitUi,
      { type: "tool_execution_end", toolCallId: "tc1", toolName: "run_checks", result: {}, isError: false },
      checksRequest("ui-forged", "tc1"),
      ...piTurn("stop", "Fixed"), settledRecord,
    ] }],
    expect: { status: "completed", committed: true } });
  assert.equal(run.status, "completed", JSON.stringify(run.error));
  assert.deepEqual(requested, [["lint"]], "a forged request after the tool call ended never reaches the host");
  assert.deepEqual(responses.map(item => item.id), ["ui-1"]);
  assert.deepEqual(JSON.parse((responses[0].response as { value: string }).value), report);
  assert.equal(run.writer_checks_calls, 1);
});

const deliveryScenarios: Array<{ name: string; delivery: "approve" | "reject" | "expire"; status: string; errorCode?: string }> = [
  { name: "S15 an approved delivery commits the exact diff on the card", delivery: "approve", status: "completed" },
  { name: "S16 a discarded delivery rolls back and keeps the patch", delivery: "reject", status: "failed", errorCode: "delivery_rejected" },
  { name: "S17 an unanswered delivery expires, rolls back and keeps the patch", delivery: "expire", status: "failed", errorCode: "delivery_expired" },
];
for (const scenario of deliveryScenarios) {
  test(scenario.name, async () => {
    const { run, commits, dirty, patches, deliveryCard } = await runScenario({ name: scenario.name, profile, deliveryApproval: true, delivery: scenario.delivery,
      attempts: [{ files: fix, records: [...piTurn("stop", "Fixed"), settledRecord] }],
      expect: { status: scenario.status as "completed" | "failed", committed: scenario.delivery === "approve" } });
    assert.equal(run.status, scenario.status, JSON.stringify(run.error));
    assert.equal(run.error?.code, scenario.errorCode);
    const delivery = deliveryCard?.delivery as Record<string, unknown>;
    assert.deepEqual(delivery.files, ["src/a.js"]);
    assert.equal(delivery.verification_status, "passed");
    assert.equal(delivery.grader_status, "passed");
    assert.match(String(delivery.delivery_digest), /^sha256:[0-9a-f]{64}$/);
    assert.match(String(delivery.excerpt), /\+export const a = 2;/);
    assert.match(String(delivery.stat), /src\/a\.js/);
    const { wait_ms: waited, ...counts } = run.approvals ?? {};
    assert.ok(typeof waited === "number" && waited >= 0);
    const outcome = { approve: "approved", reject: "rejected", expire: "expired" }[scenario.delivery];
    assert.deepEqual(counts, { requested: 1, approved: 0, rejected: 0, expired: 0, [outcome]: 1 });
    if (scenario.delivery === "approve") {
      assert.equal(commits, 1);
      assert.equal(patches.length, 0);
    } else {
      assert.equal(commits, 0);
      assert.equal(dirty, "");
      assert.equal(patches.length, 1);
      assert.match(patches[0].content, /\+export const a = 2;/);
    }
  });
}

test("delivery: a worktree changed after the card fails as delivery_candidate_changed", async () => {
  const { run, commits, dirty, patches } = await runScenario({ name: "delivery changed", profile, deliveryApproval: true, delivery: "approve",
    beforeDelivery: worktree => writeFile(path.join(worktree, "src", "a.js"), "export const a = 3;\n"),
    attempts: [{ files: fix, records: [...piTurn("stop"), settledRecord] }],
    expect: { status: "failed", committed: false } });
  assert.equal(run.error?.code, "delivery_candidate_changed");
  assert.equal(commits, 0);
  assert.equal(dirty, "");
  assert.match(patches[0]?.content ?? "", /\+export const a = 3;/);
});

test("delivery: an empty diff completes without a delivery card", async () => {
  const { run, deliveryCard, commits } = await runScenario({ name: "delivery empty", deliveryApproval: true, delivery: "approve",
    attempts: [{ files: {}, records: [...piTurn("stop", "Nothing to change"), settledRecord] }],
    expect: { status: "completed", committed: false } });
  assert.equal(run.status, "completed");
  assert.equal(deliveryCard, undefined);
  assert.equal(commits, 0);
});

test("no changes: an implement run whose writer edits nothing ends with its answer, unverified, without the gate or a delivery card", async () => {
  const { run, deliveryCard, commits, gradeCalls, dirty } = await runScenario({ name: "no changes", profile, deliveryApproval: true, delivery: "approve",
    verify: [new Error("an unchanged worktree must not be verified")],
    attempts: [{ files: {}, records: [...piTurn("stop", "The counter starts at 1, so the test expects 2."), settledRecord] }],
    expect: { status: "completed", committed: false } });
  assert.equal(run.status, "completed", JSON.stringify(run.error));
  assert.equal(run.answer, "The counter starts at 1, so the test expects 2.");
  assert.equal(run.verification_status, "skipped_no_changes");
  assert.equal(run.grader_status, "skipped_no_changes");
  assert.equal(deliveryCard, undefined);
  assert.equal(commits, 0); assert.equal(gradeCalls, 0); assert.equal(dirty, "");
  assert.equal(run.commit, undefined);
});

test("no changes: a repair that reverts the candidate ends the same way", async () => {
  const { run, prompts, commits, gradeCalls } = await runScenario({ name: "repair reverts", profile, verify: ["failed", new Error("an unchanged worktree must not be verified")],
    attempts: [
      { files: { "src/a.js": "broken\n" }, records: [...piTurn("stop", "Fixed"), settledRecord] },
      { files: { "src/a.js": "export const a = 1;\n" }, records: [...piTurn("stop", "Reverted; the original code was right."), settledRecord] },
    ],
    expect: { status: "completed", committed: false } });
  assert.equal(run.status, "completed", JSON.stringify(run.error));
  assert.equal(prompts.length, 2);
  assert.equal(run.answer, "Reverted; the original code was right.");
  assert.equal(run.verification_status, "skipped_no_changes");
  assert.deepEqual(run.attempts?.map(attempt => attempt.verification_status), ["failed", "skipped_no_changes"]);
  assert.equal(commits, 0); assert.equal(gradeCalls, 0);
});

test("S22 a fixer formats the candidate before verification, so the first attempt passes and delivers the fixed diff", async () => {
  const format = async (workspace: string) => {
    const file = path.join(workspace, "src", "a.js");
    await writeFile(file, (await readFile(file, "utf8")).replace("a=2", "a = 2"));
  };
  const { run, commits, deliveryCard } = await runScenario({ name: "S22 fixer", profile, deliveryApproval: true, delivery: "approve", fixer: format,
    attempts: [{ files: { "src/a.js": "export const a=2;\n" }, records: [...piTurn("stop", "Fixed"), settledRecord] }],
    expect: { status: "completed", committed: true } });
  assert.equal(run.status, "completed", JSON.stringify(run.error));
  assert.equal(commits, 1);
  assert.equal(run.attempts?.length, 1);
  assert.deepEqual(run.attempts?.[0]?.fixes, [{ name: "fmt", files: ["src/a.js"] }]);
  assert.equal(run.harness_metrics?.fixed_files, 1);
  const delivery = deliveryCard?.delivery as Record<string, unknown>;
  assert.match(String(delivery.excerpt), /\+export const a = 2;/, "the card shows the fixed diff the owner approves");
  assert.doesNotMatch(String(delivery.excerpt), /a=2/);
});

/** The host answers budget_status synchronously, so these scripts never pause on awaitUi. */
test("S23 the writer's budget_status dialog gets the run's dollar budget, once per turn", async () => {
  const budgetAsk = (id: string) => ({ type: "extension_ui_request", id, method: "input", title: "pi-agent/budget_status", placeholder: "" });
  const usage = (cost: number) => ({ type: "message_end", message: { role: "assistant", content: [], stopReason: "toolUse", usage: { cost: { total: cost } } } });
  const { run, responses } = await runScenario({ name: "S23 budget_status", profile,
    quality: { maxCostUsd: 4 },
    attempts: [{ files: fix, records: [
      { type: "turn_start" }, usage(3), budgetAsk("ui-b1"), budgetAsk("ui-b2"),
      ...piTurn("stop", "Fixed"), settledRecord,
    ] }],
    expect: { status: "completed", committed: true } });
  assert.equal(run.status, "completed", JSON.stringify(run.error));
  assert.deepEqual(responses.map(item => item.id), ["ui-b1"], "a second request in the same turn never reaches the host");
  assert.deepEqual(JSON.parse((responses[0].response as { value: string }).value), { used_usd: 3, limit_usd: 4 });
});

test("S23 a run without a workflow budget answers budget_status as unavailable", async () => {
  const { responses } = await runScenario({ name: "S23 budget_status unavailable",
    attempts: [{ files: fix, records: [
      { type: "turn_start" }, { type: "extension_ui_request", id: "ui-b1", method: "input", title: "pi-agent/budget_status", placeholder: "" },
      ...piTurn("stop", "Fixed"), settledRecord,
    ] }],
    expect: { status: "completed", committed: false } });
  assert.deepEqual(responses.map(item => item.id), ["ui-b1"]);
  assert.deepEqual(JSON.parse((responses[0].response as { value: string }).value), { unavailable: true });
});

test("S23 a run without a profile answers budget_status with its default ledger budget", async () => {
  const dir = await mkdtemp(path.join(tmpdir(), "s23-ledger-"));
  const ledger = new BudgetLedger(path.join(dir, "budget.sqlite"));
  try {
    const { responses } = await runScenario({ name: "S23 budget_status default budget",
      // As the server answers it: the budget the run's gateway token spends, opened at the default limit.
      budgetStatus: runId => runBudgetStatus(runId, new Map(), ledger, parseDefaultRunBudget({})),
      attempts: [{ files: fix, records: [
        { type: "turn_start" }, { type: "extension_ui_request", id: "ui-b1", method: "input", title: "pi-agent/budget_status", placeholder: "" },
        ...piTurn("stop", "Fixed"), settledRecord,
      ] }],
      expect: { status: "completed", committed: false } });
    assert.deepEqual(responses.map(item => item.id), ["ui-b1"]);
    assert.deepEqual(JSON.parse((responses[0].response as { value: string }).value), { used_usd: 0, limit_usd: 5 });
  } finally {
    ledger.close();
    await rm(dir, { recursive: true, force: true });
  }
});

test("harness: a gated run records how long each gate stage took", async () => {
  const failed = { status: "failed" as const, checks: [{ name: "candidate:pytest", status: "failed" as const, exit_code: 1 }] };
  const { run } = await runScenario({ name: "H stage timing", profile, verify: [failed, "passed"],
    attempts: [
      { files: { "src/a.js": "broken\n" }, records: [...piTurn("stop"), settledRecord] },
      { files: fix, records: [...piTurn("stop"), settledRecord] },
    ],
    expect: { status: "completed", committed: true } });
  assert.equal(run.status, "completed", JSON.stringify(run.error));
  const duration = (value: unknown) => Number.isInteger(value) && (value as number) >= 0;
  const [repaired, delivered] = run.attempts!.map(attempt => attempt.gate_timing);
  assert.ok(duration(repaired?.snapshot_ms) && duration(repaired?.verify_ms), JSON.stringify(repaired));
  assert.equal(repaired?.grade_ms, undefined, "a failed verification is never graded");
  assert.equal(repaired?.assert_unchanged_ms, undefined, "only the delivered candidate is re-checked");
  assert.ok(duration(delivered?.snapshot_ms) && duration(delivered?.verify_ms) && duration(delivered?.grade_ms) && duration(delivered?.assert_unchanged_ms), JSON.stringify(delivered));
  assert.equal(delivered?.grade_samples_ms?.length, 1);
  for (const key of ["snapshot_s", "verify_s", "grade_s", "assert_unchanged_s"] as const) assert.equal(typeof run.harness_metrics?.[key], "number", key);
  assert.equal("writer_checks_s" in run.harness_metrics!, false, "run_checks was never called");
});
