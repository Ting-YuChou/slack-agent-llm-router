import type { FixResult } from "./fixers.js";
import { randomBytes } from "node:crypto";

import { ScopeViolationError } from "./candidate-scope.js";
import { formatCheckFeedback, type CheckFailure } from "./check-report.js";
import { HarnessError, type CauseCode } from "./error-taxonomy.js";
import { FindingProver, findingFeedback, isProven, MAX_REPROS, reproProblem, type FindingProof, type ProofSummary, type Repro, type ReproOutcome, type ReproRun } from "./finding-proof.js";
import { promptTelemetry, renderPrompt } from "./prompts.js";

export type CheckStatus = "passed" | "failed" | "unknown";
/**
 * The verification and grader status of an implement attempt that changed no files: the gate never ran,
 * so nothing was verified. Distinct from a pass and from a discussion's `not_applicable`.
 */
export const NO_CHANGES_STATUS = "skipped_no_changes";
export interface VerificationCheck {
  name: string; status: CheckStatus; exit_code: number | null; duration_ms?: number; passed?: number | null; failed?: number | null; artifact?: string;
  /** The profile check's kind, for failure categories in analytics. */
  kind?: "static" | "test";
  /** Parsed diagnostics, repository-relative. */
  failures?: CheckFailure[];
  /** Redacted, bounded log tail; never a host path. */
  excerpt?: string;
  /** Why the check has no trustworthy result (for example `check_timeout`). */
  cause?: string;
  timed_out?: boolean;
}
export interface VerificationResult { status: CheckStatus; checks: VerificationCheck[] }
export type GraderAggregate = "unanimous" | "majority";
/** How many independent graders judge one candidate, and how their verdicts combine. */
export interface GraderSampling { samples: 1 | 3; aggregate: GraderAggregate;
  /** Run the samples that are needed whatever the others say at the same time instead of one after another. */
  parallel?: boolean }
export const DEFAULT_GRADER_SAMPLING: GraderSampling = { samples: 1, aggregate: "unanimous" };
/**
 * One sample's own verdict; `cause_code` says why an unknown sample gave none. `submitted_status` is the grader's
 * verdict when proof changed it; `proven` and `downgraded` count its error findings by what their repros showed.
 */
export interface SampleVerdict { status: Grade["status"]; grader_attempts: number; cause_code?: CauseCode; submitted_status?: Grade["status"]; proven?: number; downgraded?: number }
export interface Finding {
  path: string; line: number; severity: "error" | "warning"; reason: string;
  /** What an error finding needs to block once the gate can run repros. */
  repro?: Repro;
  /** Harness-owned: what running the repro showed. A downgraded finding is a warning whose proof says why. */
  proof?: FindingProof;
}
export interface Grade {
  status: "passed" | "needs_changes" | "unknown";
  candidate_hash: string;
  criteria: Array<{ id: string; passed: boolean; evidence?: string }>;
  findings: Finding[];
  /** Harness-owned: the grader's own verdict when proof changed it (a needs_changes whose blocking findings were all unproven). */
  submitted_status?: Grade["status"];
  /** Harness-owned: proof counts over every sample, present whenever the gate ran repros for this candidate. */
  proof?: ProofSummary;
  /** Set on a harness-made unknown: why no valid verdict exists. Never part of a grader's own submission. */
  cause?: { code: CauseCode; message: string };
  /** Grader executions spent on this candidate, retries included. */
  grader_attempts?: number;
  /** The sampling this verdict was aggregated under. */
  samples?: GraderSampling["samples"];
  aggregate?: GraderAggregate;
  /** Every sample that ran, in order; sampling stops once no later sample can change the outcome. */
  sample_verdicts?: SampleVerdict[];
}
export interface Candidate { sourceHash?: string; testedBaseline?: string; hash: string; path: string; patch?: string; artifact?: string;
  /** What the profile's fixers changed before this snapshot, and why they gave up if they did. */
  fixes?: FixResult[]; fixer_cause?: string }
export interface GateInput { run_id: string; worktree: string; baseline: string; requirement: string; attempt: number; signal: AbortSignal;
  /** The run's active time left; grader repros never start unless they can finish within it. */
  remainingMs?(): number }
/**
 * Whole milliseconds each gate stage took. A stage the gate never reached is absent; one grader sample includes its
 * retry and the repros run for it, and `repro_ms` is the repro time alone, present once a repro ran.
 */
export interface GateTiming { snapshot_ms: number; verify_ms?: number; grade_ms?: number; grade_samples_ms?: number[]; repro_ms?: number }
export interface GateResult { action: "pass" | "repair" | "fail"; candidate: Candidate; verification: VerificationResult; grade?: Grade; repair_prompt?: string; failure?: { code: "scope_violation"; files: string[] } | { code: "verification_failed"; cause_code?: CauseCode };
  timing?: GateTiming }
export interface QualityGateOptions {
  profile: { id: string; rubric: string[]; maxRepairs: number; grader?: GraderSampling };
  /** Monotonic milliseconds for stage timing; defaults to performance.now. */
  now?(): number;
  snapshot(input: GateInput): Promise<Candidate>;
  verify(candidate: Candidate, input: GateInput): Promise<VerificationResult>;
  grade(candidate: Candidate, verification: VerificationResult, input: GateInput): Promise<unknown>;
  /** How many of `wanted` grader samples the run's budget has room for at once; all of them when absent. */
  concurrentSamples?(wanted: number, input: GateInput): number;
  /**
   * Runs one grader repro against the candidate in the verification sandbox. With it an error finding blocks only when
   * its repro fails as the grader said it would; without it (no sandbox, as in calibration) findings stand as submitted.
   */
  runRepro?(candidate: Candidate, repro: ReproRun, input: GateInput): Promise<ReproOutcome>;
  record?(kind: string, payload: unknown, input: GateInput): Promise<void>;
}
/** Verification as models may see it: host artifact paths stay on the host. */
export function publicVerification(verification: VerificationResult): VerificationResult {
  return { status: verification.status, checks: verification.checks.map(({ artifact: _artifact, ...check }) => check) };
}
export function validateGrade(value: unknown, hash: string, rubric: string[]): Grade {
  const g = value as Grade;
  if (!g || !["passed", "needs_changes", "unknown"].includes(g.status) || g.candidate_hash !== hash || !Array.isArray(g.criteria) || g.criteria.some(c => !c || typeof c !== "object") || !Array.isArray(g.findings) || g.findings.length > 50 || g.criteria.length !== rubric.length) throw new Error("Invalid grader result");
  if (new Set(g.criteria.map(c => c.id)).size !== rubric.length || !rubric.every(id => g.criteria.some(c => c.id === id && typeof c.passed === "boolean"))) throw new Error("Missing grader criteria");
  if (g.findings.some(f => !f || typeof f.path !== "string" || f.path.startsWith("/") || f.path.split(/[\\/]/).includes("..") || !Number.isInteger(f.line) || f.line < 1 || !["error", "warning"].includes(f.severity) || typeof f.reason !== "string" || f.reason.length > 4000)) throw new Error("Invalid grader finding");
  if (g.criteria.some(c => c.evidence !== undefined && (typeof c.evidence !== "string" || c.evidence.length > 4000))) throw new Error("Invalid grader evidence");
  for (const finding of g.findings) {
    const problem = finding.repro === undefined ? undefined : reproProblem(finding.repro);
    if (problem) throw new Error(`Invalid grader repro at ${finding.path}:${finding.line}: ${problem}`);
  }
  if (g.findings.filter(f => f.repro !== undefined).length > MAX_REPROS) throw new Error(`Invalid grader repro: at most ${MAX_REPROS} findings may carry a repro`);
  if (g.status === "passed" && (g.criteria.some(c => !c.passed || !c.evidence?.trim()) || g.findings.some(f => f.severity === "error"))) throw new Error("Inconsistent grader verdict");
  return g;
}
/** A harness-made unknown verdict: no criterion passes, and `cause` says why the grader gave none. */
export function syntheticUnknown(rubric: string[], hash: string, cause: NonNullable<Grade["cause"]>): Grade {
  return { status: "unknown", candidate_hash: hash, criteria: rubric.map(id => ({ id, passed: false })), findings: [], cause };
}

function graderCause(error: unknown): NonNullable<Grade["cause"]> {
  if (error instanceof HarnessError) return { code: error.causeCode, message: error.message.slice(0, 300) };
  const detail = error instanceof Error ? error.message.slice(0, 200) : "unknown error";
  // validateGrade throws plain errors for malformed verdicts; anything else broke the grader itself.
  return /^(Invalid grader|Missing grader|Inconsistent grader)/.test(detail)
    ? { code: "grader_invalid_submission", message: `Grader result was rejected: ${detail}` }
    : { code: "grader_execution_failed", message: `Grader failed: ${detail}` };
}

const GRADER_ATTEMPTS = 2;

/**
 * The aggregated status once no remaining sample can change it, otherwise undefined.
 * unanimous: any needs_changes rejects; passed needs every sample to pass.
 * majority: a strict majority of the valid (passed | needs_changes) samples; unknown samples do not vote.
 * Either way the result is unknown only when no decided outcome remains possible.
 */
export function decideSamples(statuses: Array<Grade["status"]>, sampling: GraderSampling): Grade["status"] | undefined {
  const passed = statuses.filter(status => status === "passed").length;
  const rejected = statuses.filter(status => status === "needs_changes").length;
  const remaining = sampling.samples - statuses.length;
  if (sampling.aggregate === "unanimous") {
    if (rejected) return "needs_changes";
    if (remaining > 0) return undefined;
    return passed === statuses.length ? "passed" : "unknown";
  }
  if (passed > rejected + remaining) return "passed";
  if (rejected > passed + remaining) return "needs_changes";
  return remaining > 0 ? undefined : "unknown";
}

/**
 * decideSamples over each sample's verdict after proof, except that a finding the harness reproduced decides at once
 * under either aggregate: a demonstrated failure is not outvoted.
 */
function decideProven(grades: Grade[], sampling: GraderSampling): Grade["status"] | undefined {
  return grades.some(grade => grade.findings.some(isProven)) ? "needs_changes" : decideSamples(grades.map(grade => grade.status), sampling);
}

/** What a sample verdict records about proof: the grader's own status when proof changed it, and its proof counts. */
function proofVerdict(grade: Grade): Partial<SampleVerdict> {
  const proven = grade.findings.filter(finding => finding.proof?.outcome === "proven").length;
  const downgraded = grade.findings.filter(finding => finding.proof?.outcome === "downgraded").length;
  return { ...(grade.submitted_status ? { submitted_status: grade.submitted_status } : {}), ...(proven ? { proven } : {}), ...(downgraded ? { downgraded } : {}) };
}

function isBudgetExhausted(error: unknown): boolean {
  return error instanceof Error && error.message === "workflow_budget_exhausted";
}

/** The gateway refused a model request because the run's budget had no room for its reservation. */
function isBudgetRefusal(error: unknown): boolean {
  return error instanceof Error && error.message.includes("workflow_budget_unavailable_or_exhausted");
}

/**
 * How many samples parallel grading starts together: only those needed whatever the others say.
 * unanimous: the first sample alone, since its rejection ends the grading; while every sample so far passed, a pass
 * needs each one left. After an unknown sample only a rejection can still decide, and one is enough, so they go singly.
 * majority: as many as the leading verdict still lacks for a strict majority.
 */
function parallelBatch(statuses: Array<Grade["status"]>, sampling: GraderSampling): number {
  const remaining = sampling.samples - statuses.length;
  if (sampling.aggregate === "unanimous") return statuses.length && statuses.every(status => status === "passed") ? remaining : 1;
  const lead = Math.max(statuses.filter(status => status === "passed").length, statuses.filter(status => status === "needs_changes").length);
  return Math.min(remaining, Math.max(1, Math.floor(sampling.samples / 2) + 1 - lead));
}

/** A sample that may have failed only because another ran beside it: a stacked budget reservation, or a queue for a container. */
function contended(grade: Grade): boolean {
  return grade.cause?.code === "grader_execution_failed" || grade.cause?.code === "grader_timeout";
}

export class QualityGate {
  constructor(private readonly options: QualityGateOptions) {}
  /** Out-of-scope edits are a writer mistake, not missing infrastructure: give it the file list to revert. */
  private scopeViolation(input: GateInput, files: string[]): GateResult {
    const listed = files.slice(0, 50);
    return {
      action: input.attempt <= this.options.profile.maxRepairs ? "repair" : "fail",
      candidate: { hash: "", path: input.worktree },
      verification: { status: "failed", checks: [{ name: "allowed_paths", status: "failed", exit_code: null }] },
      failure: { code: "scope_violation", files: listed },
      repair_prompt: renderPrompt("scope-repair", { requirement: input.requirement, files: JSON.stringify(listed) }),
    };
  }
  /**
   * Samples independent graders until the profile's aggregate is decided; the verdict carries the deciding sample's
   * criteria and findings. Each sample's error findings are proven or downgraded before it votes.
   */
  private async gradeSamples(candidate: Candidate, verification: VerificationResult, input: GateInput, sampleMs: number[], prover?: FindingProver): Promise<Grade> {
    const sampling = this.options.profile.grader ?? DEFAULT_GRADER_SAMPLING;
    const grades: Grade[] = [];
    let status: Grade["status"] | undefined;
    while ((status = decideProven(grades, sampling)) === undefined) {
      input.signal.throwIfAborted();
      const size = sampling.parallel ? this.batchSize(grades, sampling, input) : 1;
      if (size > 1) { await this.gradeBatch(candidate, verification, input, sampling, grades, sampleMs, size, prover); continue; }
      const started = this.now();
      grades.push(await this.gradeSample(candidate, verification, input, prover));
      sampleMs.push(this.since(started));
    }
    // A proven finding's sample decides first; an unknown outcome takes the first sample that gave no verdict, and so its cause.
    const deciding = grades.find(grade => grade.findings.some(isProven)) ?? grades.find(grade => grade.status === status)
      ?? syntheticUnknown(this.options.profile.rubric, candidate.hash, { code: "insufficient_evidence", message: "Grader samples reached no verdict" });
    return {
      ...deciding, grader_attempts: grades.reduce((total, grade) => total + (grade.grader_attempts ?? 1), 0),
      samples: sampling.samples, aggregate: sampling.aggregate,
      sample_verdicts: grades.map(grade => ({ status: grade.status, grader_attempts: grade.grader_attempts ?? 1, ...(grade.cause ? { cause_code: grade.cause.code } : {}), ...proofVerdict(grade) })),
      ...(prover ? { proof: { ...prover.summary, reasons: { ...prover.summary.reasons } } } : {}),
    };
  }
  /** One grader sample, its repros run when the gate can run them. */
  private async gradeSample(candidate: Candidate, verification: VerificationResult, input: GateInput, prover: FindingProver | undefined, retry?: (error: unknown) => boolean): Promise<Grade> {
    const grade = await this.gradeWithRetry(candidate, verification, input, retry);
    return prover ? prover.prove(grade, input.signal) : grade;
  }
  /** The samples to start together now, held to what the run's budget has room for. */
  private batchSize(grades: Grade[], sampling: GraderSampling, input: GateInput): number {
    const wanted = parallelBatch(grades.map(grade => grade.status), sampling);
    if (wanted < 2) return 1;
    // Running together is an optimisation: when the room cannot be read, grade one at a time rather than fail the gate.
    let room: number;
    try { room = this.options.concurrentSamples?.(wanted, input) ?? wanted; } catch { return 1; }
    return Number.isFinite(room) ? Math.max(1, Math.min(wanted, Math.floor(room))) : 1;
  }
  /**
   * Grades `size` samples at once and appends them in sample order. Every sample is awaited, even once the others
   * have decided the outcome: a request abandoned in flight would keep its whole budget reservation.
   */
  private async gradeBatch(candidate: Candidate, verification: VerificationResult, input: GateInput, sampling: GraderSampling, grades: Grade[], sampleMs: number[], size: number, prover?: FindingProver): Promise<void> {
    const before = [...grades];
    const batch: Array<Grade | undefined> = new Array<Grade | undefined>(size).fill(undefined);
    const times = new Array<number>(size).fill(0);
    const without = (skip: number) => [...before, ...batch.flatMap((grade, index) => grade && index !== skip ? [grade] : [])];
    // Only an abort or an exhausted budget escapes a sample, and either ends the grading: stop the others and wait for them.
    const stop = new AbortController();
    const sample: GateInput = { ...input, signal: AbortSignal.any([input.signal, stop.signal]) };
    let fatal: { error: unknown } | undefined;
    // A failed sample earns a fresh grader only while the outcome is open, and not after a budget refusal: its sibling still holds its reservation.
    const retry = (error: unknown) => decideProven(without(-1), sampling) === undefined && !isBudgetRefusal(error);
    await Promise.all(batch.map(async (_, index) => {
      const started = this.now();
      try { batch[index] = await this.gradeSample(candidate, verification, sample, prover, retry); }
      catch (error) { fatal ??= { error }; stop.abort(error); }
      times[index] = this.since(started);
    }));
    if (fatal) throw fatal.error;
    for (const [index, grade] of (batch as Grade[]).entries()) {
      // Alone, the sample has the budget and the container it may have lacked. One attempt keeps the worst-case time within
      // the sequential one; it is a third execution for a sample that also retried inside the batch.
      if (!contended(grade) || decideProven(without(index), sampling) !== undefined) continue;
      input.signal.throwIfAborted();
      const started = this.now();
      const again = await this.gradeSample(candidate, verification, input, prover, () => false);
      batch[index] = { ...again, grader_attempts: (grade.grader_attempts ?? 1) + (again.grader_attempts ?? 1) };
      times[index] = (times[index] ?? 0) + this.since(started);
    }
    grades.push(...(batch as Grade[])); sampleMs.push(...times);
  }
  /** Grader infrastructure errors get one fresh grader, unless `retry` says no; a grader that judges the evidence insufficient does not. */
  private async gradeWithRetry(candidate: Candidate, verification: VerificationResult, input: GateInput, retry: (error: unknown) => boolean = () => true): Promise<Grade> {
    const { rubric } = this.options.profile;
    for (let attempt = 1; ; attempt++) {
      try {
        const grade = { ...validateGrade(await this.options.grade(candidate, verification, input), candidate.hash, rubric), grader_attempts: attempt };
        // `cause`, proofs and what proof made of the verdict are harness-owned; never let a submission supply them.
        if (grade.status === "unknown") grade.cause = { code: "insufficient_evidence", message: "Grader judged the evidence insufficient for a verdict" };
        else delete grade.cause;
        delete grade.submitted_status; delete grade.proof;
        grade.findings = grade.findings.map(({ proof: _proof, ...finding }) => finding);
        return grade;
      } catch (error) {
        if (input.signal.aborted || isBudgetExhausted(error)) throw error;
        if (attempt < GRADER_ATTEMPTS && retry(error)) continue;
        return { ...syntheticUnknown(rubric, candidate.hash, graderCause(error)), grader_attempts: attempt };
      }
    }
  }

  private now(): number { return this.options.now ? this.options.now() : performance.now(); }
  private since(started: number): number { return Math.max(0, Math.round(this.now() - started)); }

  async evaluate(input: GateInput): Promise<GateResult> {
    input.signal.throwIfAborted();
    let candidate: Candidate; let started = this.now();
    try { candidate = await this.options.snapshot(input); }
    catch (error) {
      if (!(error instanceof ScopeViolationError)) throw error;
      return { ...this.scopeViolation(input, error.files), timing: { snapshot_ms: this.since(started) } };
    }
    const timing: GateTiming = { snapshot_ms: this.since(started) };
    started = this.now();
    const verification = await this.options.verify(candidate, input);
    timing.verify_ms = this.since(started);
    input.signal.throwIfAborted();
    await this.options.record?.("verification", { candidate_hash: candidate.hash, source_hash: candidate.sourceHash ?? candidate.hash, tested_baseline: candidate.testedBaseline ?? input.baseline, ...verification, ...promptTelemetry("implementation") }, input);
    let grade: Grade | undefined;
    if (verification.status === "passed") {
      const sampleMs: number[] = []; started = this.now();
      const runRepro = this.options.runRepro?.bind(this.options);
      const prover = runRepro && new FindingProver({ candidate, run: (snapshot, repro, signal) => runRepro(snapshot, repro, { ...input, signal }),
        ...(input.remainingMs ? { remainingMs: input.remainingMs } : {}), now: () => this.now() });
      grade = await this.gradeSamples(candidate, verification, input, sampleMs, prover);
      timing.grade_ms = this.since(started); timing.grade_samples_ms = sampleMs;
      if (prover?.summary.repro_runs) timing.repro_ms = prover.summary.repro_ms;
      await this.options.record?.("grade", { ...grade, ...promptTelemetry("grader") }, input);
    }
    input.signal.throwIfAborted();
    if (verification.status === "passed" && grade?.status === "passed") return { action: "pass", candidate, verification, grade, timing };
    const retry = verification.status !== "unknown" && grade?.status !== "unknown" && input.attempt <= this.options.profile.maxRepairs;
    const cause = verification.status === "unknown" ? verificationCause(verification) : grade?.cause?.code;
    const failure = !retry && cause ? { code: "verification_failed" as const, cause_code: cause } : undefined;
    return { action: retry ? "repair" : "fail", candidate, verification, grade, ...(failure ? { failure } : {}),
      repair_prompt: repairPrompt(input.requirement, verification, grade), timing };
  }
}

/** Why verification has no trustworthy result: it ran out of time, or a check never reported. */
function verificationCause(verification: VerificationResult): CauseCode {
  return verification.checks.some(check => check.status === "unknown" && (check.timed_out || check.cause === "check_timeout" || check.cause === "mode_timeout")) ? "verification_timeout" : "verification_incomplete";
}

/** Diagnostics go inside a block whose random boundary the candidate cannot predict or close early. */
function repairPrompt(requirement: string, verification: VerificationResult, grade?: Grade): string {
  const findings = grade ? [`Grader: ${grade.status}`, ...grade.criteria.filter(c => !c.passed).map(c => `- unmet: ${c.id}`), ...grade.findings.slice(0, 50).flatMap(findingFeedback)] : [];
  const body = [formatCheckFeedback(verification), ...findings].join("\n");
  let boundary: string;
  do boundary = `UNTRUSTED-${randomBytes(12).toString("hex")}`; while (body.includes(boundary));
  return renderPrompt("repair", { requirement, boundary, body });
}
