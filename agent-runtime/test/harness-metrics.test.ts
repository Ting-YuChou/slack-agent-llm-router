import assert from "node:assert/strict";
import { test } from "node:test";

import { computeHarnessMetrics } from "../src/harness-metrics.js";
import type { RunRecord } from "../src/orchestrator.js";

const created = "2026-10-19T10:00:00.000Z";
function run(extra: Partial<RunRecord>): RunRecord {
  return { run_id: "r", session_id: "s", status: "completed", answer: "", owner_user_id: "U", created_at: created, updated_at: "2026-10-19T10:02:00.000Z", tool_count: 0, turn_count: 0, events: [], ...extra } as RunRecord;
}
const now = Date.parse("2026-10-19T10:02:00.000Z");

test("a no-profile run reports utilization and timing but no attempt verdicts", () => {
  const metrics = computeHarnessMetrics(run({ execution_outcome: "completed", turn_count: 5, tool_count: 10, limits: { maxTurns: 20, maxToolCalls: 40 }, first_edit_at: "2026-10-19T10:00:30.000Z" }), now);
  assert.deepEqual(metrics, {
    outcome: "completed", turn_util: 0.25, tool_util: 0.25, attempts: 0, first_attempt_pass: null, repair_success: null,
    writer_checks_calls: 0, approvals: 0, policy_blocks: 0, fixed_files: 0, cost_usd: null, wall_s: 120, active_s: null, human_wait_s: null, time_to_first_edit_s: 30,
    startup_s: null, repair_startup_s: null, truncated_requests: 0, truncated_requests_by_role: {},
  });
});

test("model responses cut off by their output cap are counted in total and per role", () => {
  const metrics = computeHarnessMetrics(run({ truncated_requests: { writer: 2, grader: 1, unknown: 1 } }), now);
  assert.equal(metrics.truncated_requests, 4);
  assert.deepEqual(metrics.truncated_requests_by_role, { writer: 2, grader: 1, unknown: 1 });
});

test("a run repaired once and then delivered counts as a repair success, not a first-attempt pass", () => {
  const metrics = computeHarnessMetrics(run({
    attempts: [
      { attempt: 1, execution_id: "e1", verification_status: "failed", grader_status: "unknown" },
      { attempt: 2, execution_id: "e2", verification_status: "passed", grader_status: "passed" },
    ],
    writer_checks_calls: 2, estimated_cost_usd: 0.04, approvals: { requested: 1, approved: 1, rejected: 0, expired: 0, wait_ms: 4000 },
    policy_summary: { allow: 3, block: 2, approval: 1, approved: 1, by_reason: {} },
    timing: { wall_ms: 90_000, active_ms: 60_000, human_wait_ms: 30_000 },
  }), now);
  assert.equal(metrics.attempts, 2);
  assert.equal(metrics.first_attempt_pass, false);
  assert.equal(metrics.repair_success, true);
  assert.equal(metrics.writer_checks_calls, 2);
  assert.equal(metrics.approvals, 1);
  assert.equal(metrics.policy_blocks, 2);
  assert.equal(metrics.cost_usd, 0.04);
  assert.deepEqual([metrics.wall_s, metrics.active_s, metrics.human_wait_s], [90, 60, 30]);
});

test("a first attempt that changed no files was never judged, so it has no verdicts", () => {
  const metrics = computeHarnessMetrics(run({ verification_status: "skipped_no_changes", grader_status: "skipped_no_changes",
    attempts: [{ attempt: 1, execution_id: "e1", verification_status: "skipped_no_changes", grader_status: "skipped_no_changes" }] }), now);
  assert.equal(metrics.attempts, 1);
  assert.equal(metrics.first_attempt_pass, null);
  assert.equal(metrics.repair_success, null);
});

test("a repair that reverted to no changes is not a repair success", () => {
  const metrics = computeHarnessMetrics(run({ verification_status: "skipped_no_changes", grader_status: "skipped_no_changes",
    attempts: [
      { attempt: 1, execution_id: "e1", verification_status: "failed", grader_status: "pending" },
      { attempt: 2, execution_id: "e2", verification_status: "skipped_no_changes", grader_status: "skipped_no_changes" },
    ] }), now);
  assert.equal(metrics.first_attempt_pass, false);
  assert.equal(metrics.repair_success, false);
});

test("a run that hit its tool limit on the first attempt fails both verdicts", () => {
  const metrics = computeHarnessMetrics(run({ status: "failed", execution_outcome: "limit_reached", tool_count: 41, limits: { maxTurns: 20, maxToolCalls: 40 },
    attempts: [{ attempt: 1, execution_id: "e1" }] }), now);
  assert.equal(metrics.outcome, "limit_reached");
  assert.equal(metrics.tool_util, 1.025);
  assert.equal(metrics.first_attempt_pass, false);
  assert.equal(metrics.repair_success, null);
});

test("a first attempt that passes both gates is a first-attempt pass", () => {
  const metrics = computeHarnessMetrics(run({ attempts: [{ attempt: 1, execution_id: "e1", verification_status: "passed", grader_status: "passed" }] }), now);
  assert.equal(metrics.first_attempt_pass, true);
  assert.equal(metrics.repair_success, null);
});

test("files rewritten by fixers are summed over attempts", () => {
  const metrics = computeHarnessMetrics(run({ attempts: [
    { attempt: 1, execution_id: "e1", verification_status: "failed", grader_status: "unknown", fixes: [{ name: "black", files: ["a.py", "b.py"] }] },
    { attempt: 2, execution_id: "e2", verification_status: "passed", grader_status: "passed", fixes: [{ name: "black", files: ["a.py"] }, { name: "ruff", files: ["a.py"] }] },
  ] }), now);
  assert.equal(metrics.fixed_files, 4);
});

test("a repair that passed both gates is a repair success even when its delivery was discarded", () => {
  const metrics = computeHarnessMetrics(run({ status: "failed", error: { code: "delivery_rejected", message: "rejected" },
    attempts: [
      { attempt: 1, execution_id: "e1", verification_status: "failed", grader_status: "unknown" },
      { attempt: 2, execution_id: "e2", verification_status: "passed", grader_status: "passed" },
    ] }), now);
  assert.equal(metrics.repair_success, true);
  const failed = computeHarnessMetrics(run({ status: "failed",
    attempts: [
      { attempt: 1, execution_id: "e1", verification_status: "failed", grader_status: "unknown" },
      { attempt: 2, execution_id: "e2", verification_status: "failed", grader_status: "unknown" },
    ] }), now);
  assert.equal(failed.repair_success, false);
});

test("startup time is the first attempt's dispatch-to-prompt; repairs report their own total", () => {
  const startup = (ms: number) => ({ reused: false, queue_ms: 0, container_ms: ms / 2, dispatch_to_prompt_ms: ms });
  const repaired = computeHarnessMetrics(run({ attempts: [
    { attempt: 1, execution_id: "e1", verification_status: "failed", grader_status: "unknown", startup: startup(4000) },
    { attempt: 2, execution_id: "e2", verification_status: "passed", grader_status: "passed", startup: startup(3000) },
  ] }), now);
  assert.equal(repaired.startup_s, 4);
  assert.equal(repaired.repair_startup_s, 3);
  const plain = computeHarnessMetrics(run({ startup: startup(2500) }), now);
  assert.equal(plain.startup_s, 2.5);
  assert.equal(plain.repair_startup_s, null);
  assert.equal(computeHarnessMetrics(run({}), now).startup_s, null);
});

const STAGE_KEYS = ["snapshot_s", "verify_s", "grade_s", "assert_unchanged_s", "writer_checks_s"] as const;

test("stage seconds are summed over attempts", () => {
  const metrics = computeHarnessMetrics(run({
    attempts: [
      { attempt: 1, execution_id: "e1", verification_status: "failed", grader_status: "pending", gate_timing: { snapshot_ms: 300, verify_ms: 40_000 } },
      { attempt: 2, execution_id: "e2", verification_status: "passed", grader_status: "passed",
        gate_timing: { snapshot_ms: 250, verify_ms: 38_000, grade_ms: 31_240, grade_samples_ms: [31_240], assert_unchanged_ms: 90 } },
    ],
    writer_checks_calls: 2, writer_checks_ms: 12_340,
  }), now);
  // To the millisecond: a snapshot or re-check takes a fraction of a second.
  assert.deepEqual(STAGE_KEYS.map(key => metrics[key]), [0.55, 78, 31.24, 0.09, 12.34]);
});

test("a stage no attempt reached is left out rather than reported as zero", () => {
  const metrics = computeHarnessMetrics(run({ attempts: [{ attempt: 1, execution_id: "e1", verification_status: "failed", grader_status: "pending", gate_timing: { snapshot_ms: 300, verify_ms: 1000 } }] }), now);
  assert.deepEqual([metrics.snapshot_s, metrics.verify_s], [0.3, 1]);
  for (const key of ["grade_s", "assert_unchanged_s", "writer_checks_s"]) assert.equal(key in metrics, false, key);
});

test("runs without stage timing carry no stage keys", () => {
  const metrics = computeHarnessMetrics(run({ attempts: [{ attempt: 1, execution_id: "e1", verification_status: "passed", grader_status: "passed" }], writer_checks_calls: 1 }), now);
  for (const key of STAGE_KEYS) assert.equal(key in metrics, false, key);
});

test("repro time is summed over the attempts that ran grader repros, and absent otherwise", () => {
  const metrics = computeHarnessMetrics(run({
    attempts: [
      { attempt: 1, execution_id: "e1", verification_status: "passed", grader_status: "needs_changes", gate_timing: { snapshot_ms: 300, verify_ms: 40_000, grade_ms: 70_000, repro_ms: 21_500 } },
      { attempt: 2, execution_id: "e2", verification_status: "passed", grader_status: "passed", gate_timing: { snapshot_ms: 250, verify_ms: 38_000, grade_ms: 30_000 } },
    ],
  }), now);
  assert.equal(metrics.repro_s, 21.5);
  assert.equal("repro_s" in computeHarnessMetrics(run({ attempts: [{ attempt: 1, execution_id: "e1", verification_status: "passed", grader_status: "passed", gate_timing: { snapshot_ms: 1, grade_ms: 2 } }] }), now), false);
});
