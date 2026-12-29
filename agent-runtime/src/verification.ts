import { execFile, spawn } from "node:child_process";
import { promisify } from "node:util";
import { createHash, randomUUID, type Hash } from "node:crypto";
import { mkdir, readFile, writeFile, lstat, copyFile, realpath, open } from "node:fs/promises";
import { constants } from "node:fs";
import path from "node:path";
import type { Readable } from "node:stream";
import { validateWorkspacePath } from "./policy.js";
import { redact } from "./telemetry.js";
import { parseRunnerRecords, untrustedExit, MAX_LOG_BYTES, type RunnerFile, type RunnerSpec } from "./verification-runner.js";
import { excerpt, MAX_REPORT_BYTES, parseDiagnostics, parseJUnit, type CheckFailure } from "./check-report.js";
import { dockerUnavailable, HarnessError } from "./error-taxonomy.js";
import type { FixerSpec } from "./fixers.js";
import type { Candidate, CheckStatus, GraderSampling, VerificationCheck, VerificationResult } from "./quality-gate.js";
import type { ReproOutcome, ReproRun } from "./finding-proof.js";
import { RESOURCE_LIMIT_FLAGS } from "./container-flags.js";
import { hardenedGitEnv } from "./worktree-manager.js";
import { readBlobs } from "./git-blobs.js";
import { isGatewayRole, OUTPUT_TOKEN_CEILING, type ProfileLimits } from "./run-budget.js";
const exec = promisify(execFile);
/** One trusted check. `{report}` in argv becomes the check's report path under /out. */
export interface VerificationCheckSpec { name: string; ciJob?: string; argv: string[]; cwd: string; timeoutMs: number; report?: { format: "junit" }; kind?: "static" | "test" }
export interface VerificationProfile {
  id: string; repository: string; image: string; rubric: string[]; allowedPaths: string[];
  baselinePaths: string[]; checks: VerificationCheckSpec[];
  maxRepairs: number; maxCostUsd: number; activeTimeoutMs: number;
  ciCheckout?: "head" | "merge";
  slack?: { team_id: string; channel_id: string; user_id: string }; workflows?: string[];
  structuredWorkflow?: { enabled: boolean; concurrency: number; maxCostUsd: number; activeTimeoutMs: number; discoveryCostUsd: number; degradeUnknown?: boolean };
  /** per_mode (default): one container per mode, each check isolated inside it, where the host allows it (settleIsolation); per_check: one container per check. */
  isolation?: "per_mode" | "per_check";
  /** The writer's own run_checks calls: which checks run by default and how many calls a run gets. */
  writerChecks?: { defaultChecks: string[]; maxCalls: number; reserveMs?: number };
  /** Deterministic formatters run on the candidate before verification; they may only touch files the diff changed. */
  fixers?: FixerSpec[];
  /** Independent grader samples per candidate and how they combine; 1 / unanimous unless the profile asks for more. */
  grader?: GraderSampling;
  /** Keep the writer's container paused between a settled attempt and its repair instead of starting a new one. */
  writerReuse?: boolean;
  /** Per-role output-token caps (writer, grader, investigator), each at most OUTPUT_TOKEN_CEILING; unnamed roles keep their built-in cap. */
  limits?: ProfileLimits;
}
export const REPORT_TOKEN = "{report}";
/** File-safe check name used for /out/<check>.report and /out/<check>.log. */
export const checkFileName = (name: string) => name.replace(/[^\w-]/g, "_");
export const reportPath = (name: string) => `/out/${checkFileName(name)}.report`;
/** argv with `{report}` replaced by the check's report path inside the verifier. */
export function checkArgv(check: VerificationCheckSpec): string[] { return check.argv.map(arg => arg.split(REPORT_TOKEN).join(reportPath(check.name))); }
const safeRelative = (p: string) => p === "." || (p.length > 0 && !path.isAbsolute(p) && !p.split(/[\\/]/).includes(".."));
export function validateProfile(raw: unknown): VerificationProfile {
  const p = raw as VerificationProfile;
  if (!p || typeof p.id !== "string" || !/^[\w.-]{1,80}$/.test(p.id) || !/^[\w.-]+\/[\w.-]+$/.test(p.repository) || typeof p.image !== "string" || !/^(?:[\w./:-]+@)?sha256:[a-f0-9]{64}$/.test(p.image)) throw new Error("Invalid verification profile identity/image");
  if (!Array.isArray(p.rubric) || !p.rubric.length || p.rubric.some(x => typeof x !== "string" || x.length > 2000) || new Set(p.rubric).size !== p.rubric.length) throw new Error("Invalid rubric");
  if (!Array.isArray(p.allowedPaths) || p.allowedPaths.some(x => typeof x !== "string" || !safeRelative(x))) throw new Error("Invalid allowed paths");
  if (!Array.isArray(p.checks) || !p.checks.length || p.checks.some(c => !c || !Array.isArray(c.argv) || !c.argv.length || c.argv.some(x => typeof x !== "string" || x.includes("\0")) || !safeRelative(c.cwd) || !Number.isInteger(c.timeoutMs) || c.timeoutMs <= 0 || typeof c.name !== "string")) throw new Error("Invalid verification command");
  if (p.writerChecks !== undefined) {
    const w = p.writerChecks;
    if (!w || typeof w !== "object" || (w.maxCalls !== undefined && (!Number.isInteger(w.maxCalls) || w.maxCalls < 1 || w.maxCalls > 10)) || (w.defaultChecks !== undefined && (!Array.isArray(w.defaultChecks) || !w.defaultChecks.length || w.defaultChecks.some(name => !p.checks.some(c => c.name === name)))) || (w.reserveMs !== undefined && (!Number.isInteger(w.reserveMs) || w.reserveMs < 60_000 || w.reserveMs > 900_000))) throw new Error("Invalid writer checks");
  }
  if (p.grader !== undefined) {
    const g = p.grader as Partial<GraderSampling> | null;
    if (!g || typeof g !== "object" || Array.isArray(g) || Object.keys(g).some(key => key !== "samples" && key !== "aggregate" && key !== "parallel") || (g.parallel !== undefined && typeof g.parallel !== "boolean") || (g.samples !== undefined && g.samples !== 1 && g.samples !== 3) || (g.aggregate !== undefined && g.aggregate !== "unanimous" && g.aggregate !== "majority")) throw new Error("Invalid grader sampling");
  }
  if (p.isolation !== undefined && !["per_mode", "per_check"].includes(p.isolation)) throw new Error("Invalid verification isolation");
  if (p.writerReuse !== undefined && typeof p.writerReuse !== "boolean") throw new Error("Invalid writer reuse");
  if (p.limits !== undefined && !validLimits(p.limits)) throw new Error(`Invalid profile limits: outputTokens takes writer, grader or investigator caps, each an integer from 1024 to ${OUTPUT_TOKEN_CEILING}`);
  if (p.fixers !== undefined && (!Array.isArray(p.fixers) || p.fixers.length > 5 || p.fixers.some(f => !f || typeof f.name !== "string" || !/^[\w.-]{1,64}$/.test(f.name) || !Array.isArray(f.argv) || !f.argv.length || f.argv.some(x => typeof x !== "string" || x.includes("\0") || x.includes(REPORT_TOKEN)) || typeof f.cwd !== "string" || !safeRelative(f.cwd) || !Number.isInteger(f.timeoutMs) || f.timeoutMs <= 0 || f.timeoutMs > 300_000) || new Set(p.fixers.map(f => f.name)).size !== p.fixers.length)) throw new Error("Invalid fixers");
  if (p.checks.some(c => c.kind !== undefined && !["static", "test"].includes(c.kind))) throw new Error("Invalid check kind");
  if (p.checks.some(c => (c.report !== undefined && (!c.report || c.report.format !== "junit")) || (c.report === undefined && c.argv.some(x => x.includes(REPORT_TOKEN))))) throw new Error("Invalid check report");
  if (p.baselinePaths !== undefined && (!Array.isArray(p.baselinePaths) || p.baselinePaths.some(x => typeof x !== "string" || !safeRelative(x)))) throw new Error("Invalid baseline paths");
  if ((p.maxRepairs !== undefined && (!Number.isInteger(p.maxRepairs) || p.maxRepairs < 0 || p.maxRepairs > 2)) || (p.maxCostUsd !== undefined && (!Number.isFinite(p.maxCostUsd) || p.maxCostUsd <= 0 || p.maxCostUsd > 1)) || (p.activeTimeoutMs !== undefined && (!Number.isInteger(p.activeTimeoutMs) || p.activeTimeoutMs <= 0 || p.activeTimeoutMs > 900_000))) throw new Error("Invalid workflow limits");
  if (p.slack && [p.slack.team_id, p.slack.channel_id, p.slack.user_id].some(value => typeof value !== "string" || !value.trim())) throw new Error("Invalid Slack mapping");
  if (p.workflows !== undefined && (!Array.isArray(p.workflows) || !p.workflows.length || p.workflows.some(value => typeof value !== "string" || !value.trim()))) throw new Error("Invalid workflow allowlist");
  if (p.ciCheckout !== undefined && !["head", "merge"].includes(p.ciCheckout)) throw new Error("Invalid CI checkout mode");
  if (!p.allowedPaths.length || new Set(p.checks.map(c => c.name)).size !== p.checks.length) throw new Error("Empty scope or duplicate checks");
  if (p.structuredWorkflow !== undefined) {
    const s = p.structuredWorkflow;
    if (!s || typeof s.enabled !== 'boolean') throw new Error('Invalid structured workflow configuration');
    const config = { enabled: s.enabled, concurrency: s.concurrency ?? 2, maxCostUsd: s.maxCostUsd ?? 5, activeTimeoutMs: s.activeTimeoutMs ?? 1_800_000, discoveryCostUsd: s.discoveryCostUsd ?? 1.5, degradeUnknown: s.degradeUnknown ?? false };
    if (!Number.isInteger(config.concurrency) || config.concurrency < 1 || config.concurrency > 4 || !Number.isFinite(config.maxCostUsd) || config.maxCostUsd <= 0 || config.maxCostUsd > 5 || !Number.isInteger(config.activeTimeoutMs) || config.activeTimeoutMs <= 0 || config.activeTimeoutMs > 1_800_000 || !Number.isFinite(config.discoveryCostUsd) || config.discoveryCostUsd <= 0 || config.discoveryCostUsd >= config.maxCostUsd || typeof config.degradeUnknown !== 'boolean') throw new Error('Invalid structured workflow limits');
    p.structuredWorkflow = config;
  }
  return { ...p, isolation: p.isolation ?? "per_mode", writerChecks: { defaultChecks: p.writerChecks?.defaultChecks ?? p.checks.map(c => c.name), maxCalls: p.writerChecks?.maxCalls ?? 4, ...(p.writerChecks?.reserveMs !== undefined ? { reserveMs: p.writerChecks.reserveMs } : {}) }, baselinePaths: p.baselinePaths ?? ["tests/", "agent-runtime/test/"], maxRepairs: Math.min(2, Math.max(0, p.maxRepairs ?? 2)), maxCostUsd: p.maxCostUsd ?? 1, activeTimeoutMs: p.activeTimeoutMs ?? 900_000, grader: { samples: p.grader?.samples ?? 1, aggregate: p.grader?.aggregate ?? "unanimous", ...(p.grader?.parallel === true ? { parallel: true } : {}) }, writerReuse: p.writerReuse ?? false };
}
const isPlainObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
/** Above the ceiling is refused, never clamped: a profile asking for more than the harness allows is a mistake to fix. */
function validLimits(limits: unknown): boolean {
  if (!isPlainObject(limits) || Object.keys(limits).some(key => key !== "outputTokens")) return false;
  const caps = limits.outputTokens;
  if (caps === undefined) return true;
  return isPlainObject(caps) && Object.entries(caps).every(([role, cap]) => isGatewayRole(role) && Number.isInteger(cap) && (cap as number) >= 1024 && (cap as number) <= OUTPUT_TOKEN_CEILING);
}
export async function loadProfile(file: string, repo: string, worktreeRoot: string) {
  const resolved = await realpath(file);
  for (const root of [repo, worktreeRoot]) {
    const relative = path.relative(await realpath(root).catch(() => path.resolve(root)), resolved);
    // "..profile.json" is inside the root; only a leading ".." segment leaves it.
    if (relative !== ".." && !relative.startsWith(`..${path.sep}`) && !path.isAbsolute(relative)) throw new Error("Verification profile must live outside the repository/worktrees");
  }
  const data = await readFile(resolved);
  return { profile: validateProfile(JSON.parse(data.toString())), checksum: createHash("sha256").update(data).digest("hex") };
}
/**
 * How this Docker host can isolate checks; `read` returns a file as a container of the verification image sees it, or "".
 * Checks may share a container only where the kernel keeps one user's processes out of each other's memory (Yama's
 * ptrace_scope). Elsewhere a check could rewrite the container's init, and with it every later result.
 */
export async function settleIsolation(configured: VerificationProfile["isolation"], read: (file: string) => Promise<string>): Promise<"per_mode" | "per_check"> {
  if (configured === "per_check") return "per_check";
  const runner = await read("/opt/pi/dist/src/verification-runner.js");
  const separated = Number.parseInt(await read("/proc/sys/kernel/yama/ptrace_scope"), 10) >= 1;
  if (!runner || (separated && !runner.includes("RUNNER_EXIT"))) throw new Error("Verification image must be rebuilt with the current per-mode runner (or set isolation: per_check)");
  return separated ? "per_mode" : "per_check";
}
interface CandidateFile { file: string; mode: number; content: Buffer }
const MAX_SNAPSHOT_FILE_BYTES = 2 * 1024 * 1024;
export class CandidateStore {
  constructor(readonly root: string) {}
  private async candidatePaths(worktree: string): Promise<string[]> {
    const paths = (await exec("git", ["ls-files", "-z", "--cached", "--others", "--exclude-standard"], { env: hardenedGitEnv(), cwd: worktree, maxBuffer: 4 * 1024 * 1024 })).stdout.split("\0").filter(Boolean);
    return [...new Set(paths)].sort();
  }
  /** The candidate's files in hash order, without protected paths or this store's own files. */
  private async *candidateFiles(worktree: string, paths: string[]): AsyncGenerator<CandidateFile> {
    let bytes = 0;
    for (const file of paths) {
      if (path.resolve(worktree, file).startsWith(path.resolve(this.root) + path.sep)) continue;
      let stat; try { stat = await lstat(path.join(worktree, file)); } catch { continue; }
      if (!stat.isFile() || stat.isSymbolicLink()) throw new Error("Candidate contains an unsupported file");
      const checked = await validateWorkspacePath(worktree, file, "read");
      if (!checked.allowed) continue;
      bytes += stat.size; if (bytes > 64 * 1024 * 1024 || stat.size > MAX_SNAPSHOT_FILE_BYTES) throw new HarnessError("snapshot_too_large", "Candidate snapshot too large");
      yield { file, mode: stat.mode, content: await readFile(path.join(worktree, file)) };
    }
  }
  /** The candidate's identity. Stored hashes are compared across restarts, so this encoding must never change. */
  private digest(hash: Hash, entry: CandidateFile): void {
    hash.update(entry.file).update("\0").update(String(entry.mode & 0o111)).update("\0").update(entry.content);
  }
  /** `baselineTree: false` skips the trusted baseline copy (candidate-only runs); an empty directory keeps the mount valid. */
  async create(worktree: string, baseline: string, runId: string, options: { baselineTree?: boolean } = {}): Promise<Candidate> {
    if (!/^[a-f0-9]{40,64}$/.test(baseline)) throw new Error("Invalid baseline");
    await exec("git", ["add", "-N", "--", "."], { env: hardenedGitEnv(), cwd: worktree });
    const patch = (await exec("git", ["diff", "--binary", baseline, "--"], { env: hardenedGitEnv(), cwd: worktree, maxBuffer: 2 * 1024 * 1024 })).stdout;
    const paths = await this.candidatePaths(worktree);
    const location = path.join(this.root, runId.replace(/[^\w-]/g, "_"), randomUUID());
    const snapshot = path.join(location, "candidate"); await mkdir(snapshot, { recursive: true, mode: 0o700 });
    const hash = createHash("sha256").update(baseline);
    for await (const entry of this.candidateFiles(worktree, paths)) {
      this.digest(hash, entry);
      const target = path.join(snapshot, entry.file); await mkdir(path.dirname(target), { recursive: true, mode: 0o700 });
      await writeFile(target, entry.content, { mode: entry.mode & 0o111 ? 0o500 : 0o400 });
    }
    const artifact = path.join(location, "candidate.patch"); await writeFile(artifact, String(redact(patch)), { mode: 0o400 });
    // Baseline test/config copies cannot be changed by the candidate.
    const baselineDir = path.join(location, "baseline"); await mkdir(baselineDir, { mode: 0o700 });
    if (options.baselineTree === false) return { hash: hash.digest("hex"), path: snapshot, patch, artifact };
    const originalFiles = (await exec("git", ["ls-tree", "-r", "-z", baseline], { env: hardenedGitEnv(), cwd: worktree })).stdout.split("\0").filter(Boolean);
    const trusted: Array<{ file: string; executable: boolean; oid: string }> = [];
    for (const entry of originalFiles) {
      const split = entry.indexOf("\t"); const file = entry.slice(split + 1);
      const [mode, type, oid] = entry.slice(0, split).split(" ");
      if (!(await validateWorkspacePath(worktree, file, "read")).allowed) continue;
      // A symlink is a blob holding its target; a gitlink has nothing to copy.
      if (type !== "blob" || !oid) throw new Error("Baseline contains an unsupported entry");
      trusted.push({ file, executable: mode === "100755", oid });
    }
    // One git process for the whole tree instead of one per file.
    let next = 0;
    for await (const blob of readBlobs(worktree, trusted.map(entry => entry.oid), MAX_SNAPSHOT_FILE_BYTES)) {
      const { file, executable } = trusted[next++]!;
      const dest = path.join(baselineDir, file); await mkdir(path.dirname(dest), { recursive: true }); await writeFile(dest, blob.data, { mode: executable ? 0o500 : 0o400 });
    }
    return { hash: hash.digest("hex"), path: snapshot, patch, artifact };
  }
  /**
   * The hash of a snapshot already taken of this worktree, recomputed without taking another: nothing is
   * written to the store, the index or the worktree. It reads the index as it is, so call it after `create`,
   * which refreshes the index first (a tracked file replaced by a directory is only settled there).
   */
  async hash(worktree: string, baseline: string): Promise<string> {
    if (!/^[a-f0-9]{40,64}$/.test(baseline)) throw new Error("Invalid baseline");
    const hash = createHash("sha256").update(baseline);
    for await (const entry of this.candidateFiles(worktree, await this.candidatePaths(worktree))) this.digest(hash, entry);
    return hash.digest("hex");
  }
  async assertUnchanged(candidate: Candidate, worktree: string, baseline: string, _runId: string) {
    if (candidate.hash !== await this.hash(worktree, baseline)) throw new HarnessError("candidate_changed", "candidate_changed_after_verification");
  }
}
/** What one verifier container produced. `exit` is null when the runner itself failed or was killed. */
export interface ContainerResult { output: string; exit: number | null; timedOut: boolean; stdout?: string }
export type RunContainer = (run: { name: string; args: string[]; timeoutMs: number; signal: AbortSignal }) => Promise<ContainerResult>;

/** Runs a docker command and returns what it printed. As in the rest of the runtime it gets only PATH from the environment, so every command reaches the Docker that runs the containers. */
export async function docker(args: string[], timeout = 0): Promise<string> {
  return (await exec("docker", args, { encoding: "utf8", timeout, env: { PATH: process.env.PATH } })).stdout;
}

/** Keeps the first MAX_LOG_BYTES of a stream and drops the rest: a noisy check still gets its result, as it does in per_mode. */
function capture(stream: Readable) {
  const chunks: Buffer[] = []; let room = MAX_LOG_BYTES; let truncated = false;
  stream.on("data", (chunk: Buffer) => {
    if (chunk.length > room) truncated = true;
    if (room > 0) chunks.push(chunk.subarray(0, room));
    room = Math.max(0, room - chunk.length);
  });
  return { text: () => Buffer.concat(chunks).toString(), marker: () => truncated ? "\n[log truncated]\n" : "" };
}

/** `docker kill` runs once a second from the deadline on; after this many the client is given up on. */
const KILL_ATTEMPTS = 5;
export const runDockerContainer: RunContainer = ({ name, args, timeoutMs, signal }) => new Promise((resolve, reject) => {
  if (signal.aborted) { resolve({ output: "", stdout: "", exit: null, timedOut: false }); return; }
  const client = spawn("docker", args, { stdio: ["ignore", "pipe", "pipe"], env: { PATH: process.env.PATH } });
  const stdout = capture(client.stdout), stderr = capture(client.stderr);
  const settle = (exit: number | null, timedOut = false) => resolve({ output: stdout.text() + stdout.marker() + stderr.text() + stderr.marker(), stdout: stdout.text(), exit, timedOut });
  const kill = () => { void docker(["kill", name], 5000).catch(() => {}); };
  let timedOut = false; let ending: NodeJS.Timeout | undefined;
  // The client passes SIGTERM on, but a container whose main process is frozen never acts on it, and a kill can fail.
  const end = () => {
    client.kill("SIGTERM");
    let attempts = 0;
    ending ??= setInterval(() => { if (attempts++ < KILL_ATTEMPTS) kill(); else { client.kill("SIGKILL"); settle(null, timedOut); } }, 1000);
  };
  const deadline = setTimeout(() => { timedOut = true; end(); }, timeoutMs);
  // A stopped run does not wait for its container to go; the caller removes it.
  const abort = () => { clearTimeout(deadline); kill(); end(); settle(null); };
  const over = () => { clearTimeout(deadline); clearInterval(ending); signal.removeEventListener("abort", abort); };
  client.once("error", error => {
    over();
    if (dockerUnavailable(error)) reject(new HarnessError("docker_unavailable", "Docker is unavailable for verification"));
    else settle(null);
  });
  client.once("close", code => {
    over();
    if (code !== 0 && dockerUnavailable({ stderr: stderr.text() })) reject(new HarnessError("docker_unavailable", "Docker is unavailable for verification"));
    else settle(timedOut || code === null || [125, 126, 127].includes(code) ? null : code, timedOut);
  });
  signal.addEventListener("abort", abort, { once: true });
});

async function removeDockerContainer(id: string): Promise<void> {
  try { await docker(["rm", "-f", id], 5000); }
  catch (error: any) { if (!/No such (?:container|object)/i.test(String(error.stderr))) throw new HarnessError("verification_stop_unconfirmed", "verification_stop_unconfirmed"); }
}

/** Host-wide limit on concurrently running verifier containers. */
export class VerifierScheduler {
  private running = 0;
  private readonly waiting: Array<() => void> = [];
  constructor(readonly concurrency: number) {
    if (!Number.isInteger(concurrency) || concurrency < 1 || concurrency > 16) throw new Error("PI_AGENT_VERIFY_CONCURRENCY must be an integer from 1 to 16");
  }
  async run<T>(work: () => Promise<T>, signal: AbortSignal): Promise<T> {
    signal.throwIfAborted();
    if (this.running >= this.concurrency) {
      await new Promise<void>((resolve, reject) => {
        const ready = () => { signal.removeEventListener("abort", abort); resolve(); };
        const abort = () => { const index = this.waiting.indexOf(ready); if (index >= 0) this.waiting.splice(index, 1); reject(signal.reason); };
        this.waiting.push(ready); signal.addEventListener("abort", abort, { once: true });
      });
    } else this.running++;
    try { return await work(); }
    finally { const next = this.waiting.shift(); if (next) next(); else this.running--; }
  }
}
export function verifyConcurrency(env: NodeJS.ProcessEnv = process.env): number {
  const raw = env.PI_AGENT_VERIFY_CONCURRENCY;
  return raw === undefined || raw === "" ? 2 : Number(raw);
}
export const verifierScheduler = new VerifierScheduler(verifyConcurrency());

/** Static checks (lint, typecheck) first: they are cheap and their diagnostics are the most precise. */
export function orderChecks(checks: VerificationCheckSpec[]): VerificationCheckSpec[] {
  return [...checks.filter(check => check.kind === "static"), ...checks.filter(check => check.kind !== "static")];
}

/** An undeclared kind runs with the tests (see orderChecks), so it is recorded as one. */
const checkKind = (check: VerificationCheckSpec) => check.kind ?? "test";

export function combineStatus(checks: VerificationCheck[]): CheckStatus {
  return checks.some(c => c.status === "unknown") ? "unknown" : checks.every(c => c.status === "passed") ? "passed" : "failed";
}

/** Starts the trusted runner. Without the flag, SIGUSR1 opens Node's debugger, and a check, being the same user, could drive the runner from it. */
const RUNNER_COMMAND = ["node", "--disable-sigusr1", "/opt/pi/dist/src/verification-entry.js"];
type Mode = "baseline" | "candidate";
/** What a check may take on top of its own timeout: its container or workspace copy, and Redis. */
export const CHECK_SETUP_MS = 15_000;
export class DockerVerifier {
  private readonly active = new Set<string>();
  private readonly runContainer: RunContainer;
  private readonly removeContainer: (id: string) => Promise<void>;
  private readonly scheduler: VerifierScheduler;
  async stop() { for (const id of this.active) await this.remove(id); }
  private async remove(id: string) { await this.removeContainer(id); this.active.delete(id); }
  constructor(private readonly profile: VerificationProfile, options: { runContainer?: RunContainer; removeContainer?: (id: string) => Promise<void>; scheduler?: VerifierScheduler } = {}) {
    this.runContainer = options.runContainer ?? runDockerContainer;
    this.removeContainer = options.removeContainer ?? removeDockerContainer;
    this.scheduler = options.scheduler ?? verifierScheduler;
  }
  /** Baseline and candidate run side by side; a failed check never hides the next one, an unknown one ends its mode. */
  async verify(candidate: Candidate, signal: AbortSignal, modes: Mode[] = ["baseline", "candidate"], checks = this.profile.checks): Promise<VerificationResult> {
    const ordered = orderChecks(checks);
    const settled = await Promise.allSettled(modes.map(mode => this.runMode(candidate, mode, ordered, signal)));
    signal.throwIfAborted();
    const failure = settled.find(result => result.status === "rejected");
    if (failure?.status === "rejected") throw failure.reason;
    const results = settled.flatMap(result => result.status === "fulfilled" ? result.value : []);
    return { status: combineStatus(results), checks: results };
  }
  private async runMode(candidate: Candidate, mode: Mode, checks: VerificationCheckSpec[], signal: AbortSignal): Promise<VerificationCheck[]> {
    const out = path.join(path.dirname(candidate.path), "out", mode); await mkdir(out, { recursive: true, mode: 0o700 });
    if (this.profile.isolation !== "per_check") return this.scheduler.run(() => this.runModeContainer(candidate, mode, checks, out, signal), signal);
    const results: VerificationCheck[] = [];
    for (const check of checks) {
      signal.throwIfAborted();
      const result = await this.scheduler.run(() => this.runCheck(candidate, mode, check, out, signal), signal);
      results.push(result);
      if (result.status === "unknown") break;
    }
    return results;
  }
  /**
   * A grader's repro: one command in the layout baseline mode verifies, the candidate's code with the baseline's
   * trusted test and config paths, so candidate edits to test set-up cannot hide the failure. Its file is written
   * only into the container's scratch workspace, never into the snapshot or the worktree. `output` is the whole log.
   */
  async repro(candidate: Candidate, run: ReproRun, signal: AbortSignal): Promise<ReproOutcome> {
    const name = `repro-${run.id}`;
    const out = path.join(path.dirname(candidate.path), "out", checkFileName(name)); await mkdir(out, { recursive: true, mode: 0o700 });
    const check: VerificationCheckSpec = { name, argv: run.argv, cwd: run.cwd, timeoutMs: run.timeoutMs, kind: "test" };
    const [result] = await this.scheduler.run(() => this.runModeContainer(candidate, "baseline", [check], out, signal, run.file ? [run.file] : []), signal);
    return { exit_code: result?.exit_code ?? null, timed_out: result?.timed_out === true, duration_ms: result?.duration_ms ?? 0,
      output: (await readLog(out, name)) ?? "", ...(result?.cause ? { cause: result.cause } : {}) };
  }
  /** One container runs the whole mode; each check gets a fresh workspace, HOME, Redis and its own timeout inside it. */
  private async runModeContainer(candidate: Candidate, mode: Mode, checks: VerificationCheckSpec[], out: string, signal: AbortSignal, files: RunnerFile[] = []): Promise<VerificationCheck[]> {
    const container = "pi-verify-" + randomUUID();
    const spec: RunnerSpec = { runner: "mode", mode, baselinePaths: this.profile.baselinePaths, checks: checks.map(check => ({ name: check.name, file: checkFileName(check.name), argv: checkArgv(check), cwd: check.cwd, timeoutMs: check.timeoutMs })), ...(files.length ? { files } : {}) };
    const args = ["run", "--rm", "--name", container, ...this.isolationArgs(candidate, out), this.profile.image, ...RUNNER_COMMAND, JSON.stringify(spec)];
    const timeoutMs = checks.reduce((total, check) => total + check.timeoutMs + CHECK_SETUP_MS, 30_000);
    this.active.add(container);
    let result: ContainerResult;
    try { result = await this.runContainer({ name: container, args, timeoutMs, signal }); }
    catch (error) {
      // No container can exist without a reachable Docker, so there is nothing left to stop.
      if (error instanceof HarnessError && error.causeCode === "docker_unavailable") this.active.delete(container);
      throw error;
    }
    finally { if (this.active.has(container)) await this.remove(container); }
    signal.throwIfAborted();
    const { records, violation: malformed } = parseRunnerRecords(result.stdout ?? "", checks.map(check => check.name));
    const results: VerificationCheck[] = [];
    for (const record of records) {
      const check = checks[record.seq - 1];
      const output = (await readLog(out, check.name)) ?? "";
      const artifact = path.join(path.dirname(candidate.path), `${mode}-${checkFileName(check.name)}.log`);
      await writeFile(artifact, String(redact(output)), { mode: 0o600 });
      const exit = record.exit !== null && [125, 126, 127].includes(record.exit) ? null : record.exit;
      results.push({ name: `${mode}:${check.name}`, kind: checkKind(check), status: exit === 0 ? "passed" : exit === null ? "unknown" : "failed", exit_code: exit, duration_ms: record.duration_ms, ...parseVerificationCounts(output), artifact,
        ...(exit === 0 ? {} : { failures: await checkFailures(check, output, out), excerpt: excerpt(output) }),
        ...(record.timed_out ? { timed_out: true, cause: "check_timeout" } : exit === null ? { cause: record.cause ?? "check_runner_failed" } : {}) });
    }
    const unknown = (check: VerificationCheckSpec, cause: string, timedOut = false): VerificationCheck => ({ name: `${mode}:${check.name}`, kind: checkKind(check), status: "unknown", exit_code: null, cause, ...(timedOut ? { timed_out: true } : {}) });
    // A complete set needs the runner's own ending behind it: a check can write records, then kill or freeze the runner.
    const unbacked = results.length === checks.length && results.at(-1)?.status !== "unknown" ? (result.timedOut ? "mode_timeout" : untrustedExit(result.exit, records)) : undefined;
    const violation = malformed ?? unbacked;
    // A forged or duplicated record means the latest accepted one cannot be trusted either.
    if (violation) results.splice(Math.max(0, results.length - 1), 1, unknown(checks[Math.max(0, results.length - 1)], violation, violation === "mode_timeout"));
    else if (results.length < checks.length && results.at(-1)?.status !== "unknown") results.push(unknown(checks[results.length], result.timedOut ? "mode_timeout" : "runner_incomplete", result.timedOut));
    return results;
  }
  private async runCheck(candidate: Candidate, mode: Mode, check: VerificationCheckSpec, out: string, signal: AbortSignal): Promise<VerificationCheck> {
    const started = performance.now();
    const container = "pi-verify-" + randomUUID();
    const args = ["run", "--rm", "--name", container, ...this.isolationArgs(candidate, out), this.profile.image, ...RUNNER_COMMAND, JSON.stringify({ ...check, argv: checkArgv(check), mode, baselinePaths: this.profile.baselinePaths })];
    this.active.add(container);
    let result: ContainerResult;
    // Nothing inside times the check, so what its set-up does not use of the allowance goes to the check.
    try { result = await this.runContainer({ name: container, args, timeoutMs: check.timeoutMs + CHECK_SETUP_MS, signal }); }
    catch (error) {
      // No container can exist without a reachable Docker, so there is nothing left to stop.
      if (error instanceof HarnessError && error.causeCode === "docker_unavailable") this.active.delete(container);
      throw error;
    }
    finally { if (this.active.has(container)) await this.remove(container); }
    signal.throwIfAborted();
    const { output, exit, timedOut } = result;
    const artifact = path.join(path.dirname(candidate.path), `${mode}-${checkFileName(check.name)}.log`);
    await writeFile(artifact, String(redact(output)), { mode: 0o600 });
    return { name: `${mode}:${check.name}`, kind: checkKind(check), status: exit === 0 ? "passed" : exit === null ? "unknown" : "failed", exit_code: exit, duration_ms: performance.now() - started, ...parseVerificationCounts(output), artifact,
      ...(exit === 0 ? {} : { failures: await checkFailures(check, output, out), excerpt: excerpt(output) }),
      ...(timedOut ? { timed_out: true, cause: "check_timeout" } : exit === null ? { cause: "check_runner_failed" } : {}) };
  }
  private isolationArgs(candidate: Candidate, out: string): string[] {
    return ["--label", "slack-pi-agent-session=true", "--network", "none", "--read-only", "--user", `${process.getuid?.()}:${process.getgid?.()}`, "--cap-drop", "ALL", "--security-opt", "no-new-privileges", ...RESOURCE_LIMIT_FLAGS, "--tmpfs", "/tmp:rw,nosuid,size=536870912", "--tmpfs", "/workspace:rw,nosuid,size=1073741824,mode=1777", "--mount", `type=bind,src=${candidate.path},dst=/candidate,readonly`, "--mount", `type=bind,src=${path.join(path.dirname(candidate.path), "baseline")},dst=/baseline,readonly`, "--mount", `type=bind,src=${out},dst=/out`];
  }
}

export function parseVerificationCounts(output: string) {
  const passed = output.match(/(\d+) passed/) ?? output.match(/(?:^|\n)(?:#|ℹ)\s*pass\s+(\d+)\b/);
  const failed = output.match(/(\d+) failed/) ?? output.match(/(?:^|\n)(?:#|ℹ)\s*fail\s+(\d+)\b/);
  return { passed: passed ? Number(passed[1]) : null, failed: failed ? Number(failed[1]) : null };
}

/** A file at a path a container could write to: read only if it is a regular file within `max` bytes, never through a symlink there, and never waiting for the other end of a named pipe. */
export async function readContainerFile(file: string, max: number): Promise<Buffer | undefined> {
  let handle;
  try { handle = await open(file, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK); }
  catch { return undefined; }
  try {
    const stat = await handle.stat();
    if (!stat.isFile() || stat.size > max) return undefined;
    return await handle.readFile();
  } finally { await handle.close(); }
}
export const readReport = (out: string, name: string) => readContainerFile(path.join(out, `${checkFileName(name)}.report`), MAX_REPORT_BYTES);
/** The runner caps logs at 8 MiB plus its truncation marker. */
export const readLog = async (out: string, name: string) => (await readContainerFile(path.join(out, `${checkFileName(name)}.log`), MAX_LOG_BYTES + 64))?.toString();

/** JUnit failures when the check has a parseable report, otherwise diagnostics parsed from its log. */
async function checkFailures(check: VerificationCheckSpec, output: string, out: string): Promise<CheckFailure[]> {
  if (check.report?.format === "junit") {
    const report = await readReport(out, check.name);
    try { if (report) { const failures = parseJUnit(report, check.cwd); if (failures.length) return failures; } } catch { /* fall back to the log */ }
  }
  return parseDiagnostics(output, check.cwd);
}
