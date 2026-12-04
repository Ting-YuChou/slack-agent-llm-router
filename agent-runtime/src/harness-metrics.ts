import type { RunRecord } from "./orchestrator.js";
import { NO_CHANGES_STATUS } from "./quality-gate.js";

/** Per-run signals for tuning the harness itself: limits, the repair loop, friction, cost. */
export interface HarnessMetrics {
  outcome: string | null;
  turn_util: number | null; tool_util: number | null;
  attempts: number; first_attempt_pass: boolean | null; repair_success: boolean | null;
  writer_checks_calls: number; approvals: number; policy_blocks: number;
  /** Files the profile's fixers rewrote, summed over attempts. */
  fixed_files: number;
  cost_usd: number | null; wall_s: number; active_s: number | null; human_wait_s: number | null;
  time_to_first_edit_s: number | null;
  /** First execution's dispatch-to-prompt time; the cold start every run pays. */
  startup_s: number | null;
  /** Dispatch-to-prompt time summed over repair attempts; what reusing a container would save. */
  repair_startup_s: number | null;
  /** Model responses the provider cut off at the output-token cap, as the gateway saw them. */
  truncated_requests: number;
  /** truncated_requests per gateway role; `unknown` for tokens issued without one. */
  truncated_requests_by_role: Record<string, number>;
  /** Gate stage time summed over attempts. Each is present only when some attempt reached that stage. */
  snapshot_s?: number; verify_s?: number; grade_s?: number; assert_unchanged_s?: number;
  /** Time grader repros ran in the sandbox (part of grade_s), summed; absent when none ran. */
  repro_s?: number;
  /** Time spent in the writer's run_checks calls; absent when it made none. */
  writer_checks_s?: number;
}

const ratio = (used: number, max: number | undefined) => max ? Math.round((used / max) * 1000) / 1000 : null;
const seconds = (ms: number) => Math.round(ms / 100) / 10;
/** Stage times are fractions of a second, so they keep millisecond precision. */
const stageSeconds = (ms: number) => Math.round(ms) / 1000;
const STAGES = { snapshot_s: "snapshot_ms", verify_s: "verify_ms", grade_s: "grade_ms", assert_unchanged_s: "assert_unchanged_ms", repro_s: "repro_ms" } as const;

/** Derived from the run alone, so it can be recomputed from any persisted record. */
export function computeHarnessMetrics(run: RunRecord, now = Date.now()): HarnessMetrics {
  const attempts = run.attempts ?? [];
  const first = attempts[0];
  // Unverified runs have no gate to pass, so they have no attempt verdicts either; nor does a first attempt
  // that changed no files, which ended the run before the gate.
  const gated = attempts.length > 0 && run.verification_status !== "unverified" && first!.verification_status !== NO_CHANGES_STATUS;
  const firstStartupMs = (first?.startup ?? run.startup)?.dispatch_to_prompt_ms;
  const created = Date.parse(run.created_at);
  const stages: Partial<Record<keyof typeof STAGES, number>> = {};
  for (const [metric, field] of Object.entries(STAGES) as Array<[keyof typeof STAGES, typeof STAGES[keyof typeof STAGES]]>) {
    const measured = attempts.map(attempt => attempt.gate_timing?.[field]).filter((ms): ms is number => typeof ms === "number");
    if (measured.length) stages[metric] = stageSeconds(measured.reduce((sum, ms) => sum + ms, 0));
  }
  return {
    outcome: run.execution_outcome ?? null,
    turn_util: ratio(run.turn_count, run.limits?.maxTurns),
    tool_util: ratio(run.tool_count, run.limits?.maxToolCalls),
    attempts: attempts.length,
    first_attempt_pass: gated ? first!.verification_status === "passed" && first!.grader_status === "passed" : null,
    // The repaired candidate passed both gates; what the owner then did with the delivery is not a repair outcome.
    repair_success: gated && attempts.length > 1 ? attempts.at(-1)!.verification_status === "passed" && attempts.at(-1)!.grader_status === "passed" : null,
    writer_checks_calls: run.writer_checks_calls ?? 0,
    approvals: run.approvals?.requested ?? 0,
    policy_blocks: run.policy_summary?.block ?? 0,
    fixed_files: attempts.reduce((sum, attempt) => sum + (attempt.fixes ?? []).reduce((files, fix) => files + fix.files.length, 0), 0),
    cost_usd: run.estimated_cost_usd ?? null,
    wall_s: seconds(run.timing?.wall_ms ?? Math.max(0, (Date.parse(run.updated_at) || now) - created)),
    active_s: run.timing ? seconds(run.timing.active_ms) : null,
    human_wait_s: run.timing ? seconds(run.timing.human_wait_ms) : null,
    time_to_first_edit_s: run.first_edit_at ? seconds(Date.parse(run.first_edit_at) - created) : null,
    startup_s: firstStartupMs === undefined ? null : seconds(firstStartupMs),
    repair_startup_s: attempts.length > 1 ? seconds(attempts.slice(1).reduce((sum, attempt) => sum + (attempt.startup?.dispatch_to_prompt_ms ?? 0), 0)) : null,
    truncated_requests: Object.values(run.truncated_requests ?? {}).reduce((sum, count) => sum + count, 0),
    truncated_requests_by_role: { ...run.truncated_requests },
    ...stages,
    ...(run.writer_checks_ms === undefined ? {} : { writer_checks_s: stageSeconds(run.writer_checks_ms) }),
  };
}
