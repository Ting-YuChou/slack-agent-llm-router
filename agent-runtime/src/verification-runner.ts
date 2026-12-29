// Per-mode check runner inside the credential-free verification container. Its checks run beside it as the same user:
// they can write to its stdout, and kill or freeze it, because PID 1 is the container's init and not the runner.
// They cannot choose its exit status, so the host believes its records only when that status backs them. This takes a
// kernel that keeps them out of the runner's and init's memory, which settleIsolation() in verification.ts sees to.
import { spawn } from "node:child_process";
import { chmodSync, cpSync, createWriteStream, existsSync, mkdirSync, readdirSync, readFileSync, realpathSync, rmSync, statSync, symlinkSync, writeFileSync } from "node:fs";
import { createConnection } from "node:net";
import path from "node:path";

export const WORKSPACE = "/workspace/check";
export const MAX_LOG_BYTES = 8 * 1024 * 1024;

export interface RunnerCheck { name: string; file: string; argv: string[]; cwd: string; timeoutMs: number }
/** A file written into the scratch workspace only, such as a grader's repro test; it must not exist there yet. */
export interface RunnerFile { path: string; content: string }
export interface RunnerSpec { runner: "mode"; mode: "baseline" | "candidate"; baselinePaths: string[]; checks: RunnerCheck[]; files?: RunnerFile[] }
/** One line on the runner's stdout per finished check, in order. */
export interface RunnerRecord { pi_verify: 1; seq: number; name: string; exit: number | null; timed_out: boolean; duration_ms: number; log_truncated: boolean; cause?: string }
export interface ExecuteResult { exit: number | null; timedOut: boolean; logTruncated: boolean; cause?: string }

export interface RunnerDeps {
  /** Recreates the workspace from the candidate (baseline paths restored in baseline mode); returns the check's cwd. */
  prepareWorkspace(spec: RunnerSpec, check: RunnerCheck): string;
  /** Fresh HOME and TMPDIR plus a task-local Redis; returns them as environment. */
  startServices(seq: number): Promise<Record<string, string>>;
  execute(check: RunnerCheck, options: { cwd: string; env: Record<string, string>; logPath: string; timeoutMs: number; maxLogBytes: number }): Promise<ExecuteResult>;
  /** Kills every process the check (or its services) left behind; rejects when some are still alive. */
  reap(): Promise<void>;
  emit(line: string): void;
  now(): number;
}

export function checkEnv(services: Record<string, string>): Record<string, string> {
  return { PATH: process.env.PATH ?? "/usr/local/bin:/usr/bin:/bin", PYTHONDONTWRITEBYTECODE: "1", PYTHONNOUSERSITE: "1", ...services };
}

/** Runs every check of one mode in order; a check without a trustworthy result ends the mode. */
export async function runModeChecks(spec: RunnerSpec, deps: RunnerDeps): Promise<RunnerRecord[]> {
  const records: RunnerRecord[] = [];
  for (const [index, check] of spec.checks.entries()) {
    const seq = index + 1; const started = deps.now();
    let result: ExecuteResult;
    try {
      const cwd = deps.prepareWorkspace(spec, check);
      const env = checkEnv(await deps.startServices(seq));
      result = await deps.execute(check, { cwd, env, logPath: path.join("/out", `${check.file}.log`), timeoutMs: check.timeoutMs, maxLogBytes: MAX_LOG_BYTES });
    } catch { result = { exit: null, timedOut: false, logTruncated: false, cause: "check_setup_failed" }; }
    // A process that outlives its check could tamper with the next one, so the mode ends here.
    try { await deps.reap(); } catch { result = { ...result, exit: null, cause: result.cause ?? "check_processes_survived" }; }
    const record: RunnerRecord = { pi_verify: 1, seq, name: check.name, exit: result.exit, timed_out: result.timedOut, duration_ms: Math.max(0, deps.now() - started), log_truncated: result.logTruncated, ...(result.cause ? { cause: result.cause } : {}) };
    records.push(record); deps.emit(`${JSON.stringify(record)}\n`);
    if (record.exit === null) break;
  }
  return records;
}

/**
 * Validates the runner's stdout against the checks the host asked for. Anything but a strictly
 * ordered, duplicate-free sequence of records is a protocol violation and the mode is unknown.
 */
export function parseRunnerRecords(stdout: string, expected: string[]): { records: RunnerRecord[]; violation?: string } {
  const records: RunnerRecord[] = [];
  for (const line of stdout.split("\n")) {
    if (!line.trim()) continue;
    let record: RunnerRecord;
    try { record = JSON.parse(line); } catch { return { records, violation: "runner_output_invalid" }; }
    const index = records.length;
    if (!record || record.pi_verify !== 1 || typeof record.seq !== "number") return { records, violation: "runner_output_invalid" };
    if (record.seq <= index) return { records, violation: "runner_record_duplicate" };
    if (record.seq !== index + 1 || record.name !== expected[index]) return { records, violation: "runner_record_out_of_order" };
    if ((record.exit !== null && !Number.isInteger(record.exit)) || typeof record.timed_out !== "boolean" || typeof record.duration_ms !== "number") return { records, violation: "runner_output_invalid" };
    if (index > 0 && records[index - 1].exit === null) return { records, violation: "runner_record_after_stop" };
    records.push(record);
  }
  return { records };
}

/** The mode runner's exit status: every check passed, or it finished and some check did not. Any other status means it never finished. */
export const RUNNER_EXIT = { passed: 0, notPassed: 10 } as const;
export function runnerExit(spec: RunnerSpec, records: RunnerRecord[]): number {
  return records.length === spec.checks.length && records.every(record => record.exit === 0) ? RUNNER_EXIT.passed : RUNNER_EXIT.notPassed;
}

/**
 * Why a complete set of records is still not to be believed, or undefined when it is. A forged pass has to replace the
 * runner's own record, and a runner that was stopped from writing it, or that wrote a failure, does not end with the
 * status of a pass. A record of a failure needs nothing to back it.
 */
export function untrustedExit(exit: number | null, records: RunnerRecord[]): string | undefined {
  if (exit !== RUNNER_EXIT.passed && exit !== RUNNER_EXIT.notPassed) return "runner_killed";
  return exit === RUNNER_EXIT.notPassed && records.every(record => record.exit === 0) ? "runner_exit_mismatch" : undefined;
}

function writable(directory: string) {
  chmodSync(directory, 0o700);
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    const file = path.join(directory, entry.name);
    if (entry.isDirectory()) writable(file);
    else if (entry.isFile()) chmodSync(file, statSync(file).mode & 0o111 ? 0o700 : 0o600);
    else throw new Error("Unsupported candidate file");
  }
}

/**
 * Writes new files into a scratch workspace: never over anything already there, never through a symlink out of it.
 * The workspace is a copy, so nothing written here reaches the candidate snapshot or the worktree.
 */
export function writeNewFiles(root: string, files: RunnerFile[]): void {
  const base = realpathSync(root);
  const inside = (target: string) => target === base || target.startsWith(base + path.sep);
  for (const file of files) {
    const target = path.resolve(base, file.path);
    if (target === base || !inside(target)) throw new Error("Invalid scratch file path");
    mkdirSync(path.dirname(target), { recursive: true, mode: 0o700 });
    if (!inside(realpathSync(path.dirname(target)))) throw new Error("Invalid scratch file path");
    writeFileSync(target, file.content, { mode: 0o600, flag: "wx" });
  }
}

/** Empties the disk the workspace is on: tools also read settings from the directories above theirs, so a file left there would reach the next check. */
export function clearScratch(disk = path.dirname(WORKSPACE)): void {
  for (const entry of readdirSync(disk)) rmSync(path.join(disk, entry), { recursive: true, force: true });
}

/** Copies the read-only candidate into a fresh workspace; baseline mode restores the trusted test/config paths, then `files` are added. */
export function prepareWorkspace(mode: RunnerSpec["mode"], baselinePaths: string[], checkCwd: string, files: RunnerFile[] = []): string {
  clearScratch();
  mkdirSync(WORKSPACE, { mode: 0o700 });
  cpSync("/candidate", WORKSPACE, { recursive: true, force: true, preserveTimestamps: false, mode: 0 });
  writable(WORKSPACE);
  if (mode === "baseline") for (const name of baselinePaths) {
    const source = path.resolve("/baseline", name), target = path.resolve(WORKSPACE, name);
    if (!source.startsWith("/baseline/") || !target.startsWith(WORKSPACE + "/")) throw new Error("Invalid baseline path");
    rmSync(target, { recursive: true, force: true });
    if (existsSync(source)) cpSync(source, target, { recursive: true, force: true });
  }
  writable(WORKSPACE);
  mkdirSync(path.join(WORKSPACE, "agent-runtime"), { recursive: true });
  if (!existsSync(path.join(WORKSPACE, "agent-runtime/node_modules"))) symlinkSync("/opt/pi/node_modules", path.join(WORKSPACE, "agent-runtime/node_modules"));
  writeNewFiles(WORKSPACE, files);
  const cwd = path.resolve(WORKSPACE, checkCwd);
  if (cwd !== WORKSPACE && !cwd.startsWith(WORKSPACE + "/")) throw new Error("Invalid check cwd");
  return cwd;
}

async function redisReady(): Promise<boolean> {
  for (let attempt = 0; attempt < 50; attempt++) {
    const ready = await new Promise<boolean>(resolve => { const socket = createConnection({ host: "127.0.0.1", port: 6379 }); socket.once("connect", () => { socket.destroy(); resolve(true); }); socket.once("error", () => resolve(false)); socket.setTimeout(100, () => { socket.destroy(); resolve(false); }); });
    if (ready) return true;
    await new Promise(resolve => setTimeout(resolve, 50));
  }
  return false;
}

/** Fresh HOME, TMPDIR and a task-local Redis that cannot reach any host or shared instance. */
export async function startServices(seq: number): Promise<Record<string, string>> {
  const root = `/tmp/check-${seq}`;
  rmSync(root, { recursive: true, force: true });
  for (const dir of ["home", "tmp", "redis"]) mkdirSync(path.join(root, dir), { recursive: true, mode: 0o700 });
  const redis = spawn("redis-server", ["--bind", "127.0.0.1", "--port", "6379", "--save", "", "--appendonly", "no", "--dir", path.join(root, "redis")], { stdio: "ignore", detached: true });
  const failed = new Promise<boolean>(resolve => redis.once("error", () => resolve(false)));
  if (!await Promise.race([redisReady(), failed])) throw new Error("redis_unavailable");
  return { HOME: path.join(root, "home"), TMPDIR: path.join(root, "tmp"), REDIS_HOST: "127.0.0.1", REDIS_PORT: "6379", REDIS_URL: "redis://127.0.0.1:6379/0" };
}

/** Runs one check in its own process group with a hard timeout; output goes only to its capped log. */
export function execute(check: RunnerCheck, options: { cwd: string; env: Record<string, string>; logPath: string; timeoutMs: number; maxLogBytes: number }): Promise<ExecuteResult> {
  return new Promise(resolve => {
    // An earlier check could have put a named pipe there, which would hold the runner, or a symlink.
    rmSync(options.logPath, { recursive: true, force: true });
    const log = createWriteStream(options.logPath, { mode: 0o600, flags: "wx" });
    let bytes = 0; let logTruncated = false; let timedOut = false; let settled = false;
    const write = (chunk: Buffer) => {
      if (logTruncated) return;
      if (bytes + chunk.length > options.maxLogBytes) { log.write(chunk.subarray(0, options.maxLogBytes - bytes)); log.write("\n[log truncated]\n"); logTruncated = true; return; }
      bytes += chunk.length; log.write(chunk);
    };
    const child = spawn(check.argv[0], check.argv.slice(1), { cwd: options.cwd, env: options.env, stdio: ["ignore", "pipe", "pipe"], detached: true });
    child.stdout.on("data", write); child.stderr.on("data", write);
    // 'exit' may come before or after the pipes close; remember closes that already happened.
    const closed = [child.stdout, child.stderr].map(stream => new Promise(done => stream.once("close", done)));
    const killGroup = () => { try { if (child.pid) process.kill(-child.pid, "SIGKILL"); } catch { /* already gone */ } };
    const timer = setTimeout(() => { timedOut = true; killGroup(); }, options.timeoutMs);
    const finish = (result: ExecuteResult) => {
      if (settled) return; settled = true; clearTimeout(timer); killGroup();
      // Leftover processes may hold the pipes open; the reaper kills them, so do not wait long.
      const close = setTimeout(() => { child.stdout.destroy(); child.stderr.destroy(); }, 1000);
      const done = () => { clearTimeout(close); log.end(() => resolve({ ...result, logTruncated })); };
      Promise.all(closed).then(done, done);
    };
    child.once("error", () => finish({ exit: null, timedOut: false, logTruncated, cause: "check_spawn_failed" }));
    child.once("exit", code => finish(timedOut ? { exit: null, timedOut: true, logTruncated, cause: "check_timeout" } : { exit: code ?? null, timedOut: false, logTruncated, ...(code === null ? { cause: "check_killed" } : {}) }));
  });
}

/**
 * Live processes other than this runner and PID 1, the container's init, which nothing inside can kill.
 * Zombies are already dead. A process chooses its own name, so the state is what follows the last ")".
 */
export function leftovers(proc = "/proc", self = process.pid): number[] {
  return readdirSync(proc).filter(name => /^\d+$/.test(name)).map(Number).filter(pid => pid !== 1 && pid !== self).filter(pid => {
    try { const stat = readFileSync(path.join(proc, String(pid), "stat"), "utf8"); return !stat.slice(stat.lastIndexOf(")")).startsWith(") Z"); }
    catch { return false; }
  });
}

/**
 * SIGKILLs every process the check left behind, and rejects if some are still alive after five seconds. One kill(-1)
 * reaches them all at once, except PID 1 and this runner; going through /proc would miss a process that keeps forking.
 */
export async function reap(): Promise<void> {
  if (!existsSync("/proc/self/stat")) return;
  try { process.kill(-1, "SIGKILL"); } catch { /* nothing was left */ }
  for (let round = 0; round < 250; round++) {
    if (!leftovers().length) return;
    await new Promise(resolve => setTimeout(resolve, 20));
  }
  throw new Error("check_processes_survived");
}

export const containerDeps: RunnerDeps = {
  prepareWorkspace: (spec, check) => prepareWorkspace(spec.mode, spec.baselinePaths, check.cwd, spec.files),
  startServices, execute, reap,
  emit: line => { process.stdout.write(line); },
  now: () => performance.now(),
};
