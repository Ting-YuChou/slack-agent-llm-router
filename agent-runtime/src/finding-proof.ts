import { createHash } from "node:crypto";
import path from "node:path";

import { excerpt, stripAnsi } from "./check-report.js";
import { HarnessError } from "./error-taxonomy.js";
import type { Candidate, Finding, Grade } from "./quality-gate.js";

/**
 * A grader's evidence that an error finding is real: a command the harness runs against the candidate, and the
 * text its failure prints. The grader only writes it; the harness runs it in the verification sandbox.
 */
export interface Repro {
  /** Run from `cwd`, repository-relative (default the root), without a shell unless argv asks for one. */
  argv: string[]; cwd?: string;
  /** A new test file, written only into the sandbox's scratch workspace; it must not exist in the candidate. */
  file?: { path: string; content: string };
  /** Text the failing run prints, such as the assertion message. */
  expect: string;
}
export type ProofReason =
  /** Proven: the run exited non-zero and printed `expect`. */
  | "repro_failed"
  | "repro_passed" | "output_mismatch" | "repro_timeout" | "repro_error" | "no_repro" | "time_budget";
/** Harness-owned: what running a finding's repro showed. A grader's submission never supplies it. */
export interface FindingProof {
  outcome: "proven" | "downgraded"; reason: ProofReason;
  exit_code?: number | null; duration_ms?: number;
  /** Why the run gave no exit code (for example `check_timeout`, `check_setup_failed`). */
  cause?: string;
  /** The redacted tail of the run's output. */
  output?: string;
}
/** Proof counts over every sample of one candidate, for grader calibration. */
export interface ProofSummary { proven: number; downgraded: number; reasons: Partial<Record<ProofReason, number>>; repro_runs: number; repro_ms: number }
/** One repro the harness runs: in the verification sandbox, under the timeout the gate chose. */
export interface ReproRun { id: string; argv: string[]; cwd: string; file?: { path: string; content: string }; timeoutMs: number }
/** What the sandbox reports for one repro. `output` is the whole log, not an excerpt. */
export interface ReproOutcome { exit_code: number | null; timed_out: boolean; duration_ms: number; output: string; cause?: string }

/** Graders may attach at most this many repros to one verdict. */
export const MAX_REPROS = 3;
export const MAX_REPRO_FILE_BYTES = 16 * 1024;
const MAX_ARGV = 32;
const MAX_ARG_CHARS = 4096;
const MAX_PATH_CHARS = 200;
const MAX_EXPECT_CHARS = 200;
/** One repro's own timeout, unless the run has less time left. */
export const REPRO_TIMEOUT_MS = 120_000;
/** Container start, workspace copy and Redis start-up around a repro; DockerVerifier gives a one-check mode this much on top. */
export const REPRO_OVERHEAD_MS = 45_000;
/** Kept back from the run's time left for the rest of the gate and delivery. */
export const REPRO_RESERVE_MS = 30_000;
/** A repro that cannot get this long is not started. */
export const MIN_REPRO_MS = 10_000;
/** The output kept for matching `expect`: the log's tail, so nine repros in flight cannot hold 8 MiB each. */
const MATCH_CHARS = 1024 * 1024;
const PROOF_OUTPUT_BYTES = 4 * 1024;

const CONTROL = /[\u0000-\u001f\u007f]/;
const safeRelative = (value: unknown, allowRoot: boolean): value is string => typeof value === "string" && value.length > 0 && value.length <= MAX_PATH_CHARS
  && !CONTROL.test(value) && !path.isAbsolute(value) && !value.startsWith("\\") && !value.split(/[\\/]/).includes("..")
  && (allowRoot || path.posix.normalize(value.replace(/\\/g, "/")) !== ".");
const isPlainObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);

/** Why a submitted repro is malformed, or undefined when it is well-formed. Messages go back to the grader. */
export function reproProblem(value: unknown): string | undefined {
  if (!isPlainObject(value)) return "repro must be an object with argv and expect";
  const unknownKey = Object.keys(value).find(key => !["argv", "cwd", "file", "expect"].includes(key));
  if (unknownKey) return `repro takes argv, cwd, file and expect, not ${JSON.stringify(unknownKey.slice(0, 40))}`;
  const { argv, cwd, file, expect } = value;
  if (!Array.isArray(argv) || !argv.length || argv.length > MAX_ARGV || argv.some(arg => typeof arg !== "string" || arg.length > MAX_ARG_CHARS || arg.includes("\0")) || !argv[0])
    return `repro argv must be 1-${MAX_ARGV} strings of at most ${MAX_ARG_CHARS} characters, the first one the program`;
  if (cwd !== undefined && !safeRelative(cwd, true)) return "repro cwd must be a repository-relative directory";
  if (file !== undefined) {
    if (!isPlainObject(file) || typeof file.content !== "string") return "repro file must be { path, content }";
    if (!safeRelative(file.path, false) || file.path.split(/[\\/]/).some(part => part === ".git" || part === "node_modules"))
      return "repro file path must be a new repository-relative file outside .git and node_modules";
    if (Buffer.byteLength(file.content) > MAX_REPRO_FILE_BYTES || file.content.includes("\0")) return `repro file content must be text of at most ${MAX_REPRO_FILE_BYTES} bytes`;
  }
  if (typeof expect !== "string" || !expect.trim() || expect.length > MAX_EXPECT_CHARS || /[\r\n]/.test(expect))
    return `repro expect must be one line of at most ${MAX_EXPECT_CHARS} characters that the failing run prints`;
  return undefined;
}

/** Writer-facing words for why a finding does not block. */
export const NOT_BLOCKING: Record<Exclude<ProofReason, "repro_failed">, string> = {
  repro_passed: "its repro passed", output_mismatch: "its repro did not print the expected failure", repro_timeout: "its repro timed out",
  repro_error: "its repro could not run", no_repro: "it has no repro", time_budget: "no time was left to run its repro",
};

const downgraded = (reason: ProofReason, run?: Omit<FindingProof, "outcome" | "reason">): FindingProof => ({ outcome: "downgraded", reason, ...run });

/** Decides a finding from its repro's run: proven only when it ran, exited non-zero and printed what the grader said it would. */
export function classifyRun(outcome: ReproOutcome, expect: string): FindingProof {
  const run = { exit_code: outcome.exit_code, duration_ms: Math.round(outcome.duration_ms), ...(outcome.cause ? { cause: outcome.cause } : {}), output: excerpt(outcome.output, PROOF_OUTPUT_BYTES) };
  if (outcome.timed_out) return downgraded("repro_timeout", run);
  if (outcome.exit_code === null) return downgraded("repro_error", run);
  if (outcome.exit_code === 0) return downgraded("repro_passed", run);
  if (!stripAnsi(outcome.output).includes(expect)) return downgraded("output_mismatch", run);
  return { outcome: "proven", reason: "repro_failed", ...run };
}

/** A finding with a proof the harness ran, not one it was handed. */
export const isProven = (finding: Finding): boolean => finding.severity === "error" && finding.proof?.outcome === "proven";

/**
 * Runs the repros of one candidate's error findings, at most once each per candidate however many samples submit
 * the same one, and keeps an error only when its run proves it. Everything else becomes a warning saying why.
 */
export class FindingProver {
  readonly summary: ProofSummary = { proven: 0, downgraded: 0, reasons: {}, repro_runs: 0, repro_ms: 0 };
  private readonly runs = new Map<string, Promise<ReproOutcome>>();
  constructor(private readonly options: {
    candidate: Candidate;
    run(candidate: Candidate, repro: ReproRun, signal: AbortSignal): Promise<ReproOutcome>;
    /** The run's active time left; absent means no deadline but the repro's own timeout. */
    remainingMs?(): number;
    now(): number;
  }) {}

  /**
   * A needs_changes verdict with each error finding proven or downgraded. When proof downgraded a finding and
   * nothing blocks any more, the verdict passes only if every criterion passed with evidence, as validateGrade requires.
   * `signal` is the sample's: when it aborts, its repros stop and the abort escapes rather than becoming a downgrade.
   */
  async prove(grade: Grade, signal: AbortSignal): Promise<Grade> {
    if (grade.status !== "needs_changes" || !grade.findings.some(finding => finding.severity === "error")) return grade;
    const findings: Finding[] = [];
    // One at a time: a sample's repros share the run's time left.
    for (const finding of grade.findings) {
      if (finding.severity !== "error") { findings.push(finding); continue; }
      const proof = await this.proof(finding, signal);
      this.summary[proof.outcome === "proven" ? "proven" : "downgraded"] += 1;
      this.summary.reasons[proof.reason] = (this.summary.reasons[proof.reason] ?? 0) + 1;
      findings.push({ ...finding, severity: proof.outcome === "proven" ? "error" : "warning", proof });
    }
    const passes = !findings.some(finding => finding.severity === "error") && grade.criteria.every(criterion => criterion.passed && criterion.evidence?.trim());
    return passes ? { ...grade, status: "passed", submitted_status: grade.status, findings } : { ...grade, findings };
  }

  private async proof(finding: Finding, signal: AbortSignal): Promise<FindingProof> {
    const repro = finding.repro;
    if (!repro) return downgraded("no_repro");
    const key = createHash("sha256").update(JSON.stringify([repro.argv, repro.cwd ?? ".", repro.file ?? null])).digest("hex");
    let pending = this.runs.get(key);
    if (!pending) {
      const timeoutMs = this.timeoutMs();
      if (timeoutMs === undefined) return downgraded("time_budget");
      pending = this.execute({ id: key.slice(0, 16), argv: repro.argv, cwd: repro.cwd ?? ".", ...(repro.file ? { file: repro.file } : {}), timeoutMs }, signal);
      this.runs.set(key, pending);
    }
    return classifyRun(await pending, repro.expect);
  }

  /** The repro's own timeout, cut to what the run can spare; undefined when that is too short to be worth starting. */
  private timeoutMs(): number | undefined {
    const left = this.options.remainingMs?.() ?? Number.POSITIVE_INFINITY;
    const timeoutMs = Math.min(REPRO_TIMEOUT_MS, Math.floor(left - REPRO_RESERVE_MS - REPRO_OVERHEAD_MS));
    return timeoutMs >= MIN_REPRO_MS ? timeoutMs : undefined;
  }

  /** A run that cannot start or report is unproven; only an abort of the whole run escapes. */
  private async execute(run: ReproRun, signal: AbortSignal): Promise<ReproOutcome> {
    signal.throwIfAborted();
    const started = this.options.now();
    try {
      const outcome = await this.options.run(this.options.candidate, run, signal);
      return { ...outcome, output: outcome.output.slice(-MATCH_CHARS) };
    } catch (error) {
      if (signal.aborted) throw error;
      const cause = error instanceof HarnessError ? error.causeCode : "repro_runner_failed";
      return { exit_code: null, timed_out: false, duration_ms: this.options.now() - started, output: "", cause };
    } finally {
      this.summary.repro_runs += 1;
      this.summary.repro_ms += Math.max(0, Math.round(this.options.now() - started));
    }
  }
}

/** Repair-prompt lines for one finding: a proven one carries its repro and the failing output, a downgraded one says why it does not block. */
export function findingFeedback(finding: Finding): string[] {
  const head = `- ${finding.path}:${finding.line} [${finding.severity}] ${finding.reason.slice(0, 500)}`;
  const proof = finding.proof;
  if (proof?.outcome === "downgraded" && proof.reason !== "repro_failed") return [`${head} (not blocking: ${NOT_BLOCKING[proof.reason]})`];
  if (proof?.outcome !== "proven" || !finding.repro) return [head];
  const { repro } = finding;
  return [head,
    "  The harness ran this repro against your change, in a scratch copy with the baseline's tests and config (it is not in your worktree), and it failed:",
    ...(repro.file ? [`  file ${repro.file.path}:`, indent(repro.file.content)] : []),
    `  command (cwd ${repro.cwd ?? "."}): ${JSON.stringify(repro.argv)}`,
    `  exit ${proof.exit_code ?? "none"}; output tail:`, indent(proof.output ?? "")];
}
const indent = (text: string) => text.replace(/\s+$/, "").split("\n").map(line => `    ${line}`).join("\n");
