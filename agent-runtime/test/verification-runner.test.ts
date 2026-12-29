import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { closeSync, constants as fsConstants, lstatSync, mkdirSync, openSync, symlinkSync } from "node:fs";
import { mkdtemp, mkdir, open, readdir, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { createServer, type AddressInfo } from "node:net";
import { constants, tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";

import { DockerVerifier, runDockerContainer, settleIsolation, VerifierScheduler, validateProfile, type ContainerResult, type RunContainer } from "../src/verification.js";
import { clearScratch, execute, leftovers, parseRunnerRecords, RUNNER_EXIT, runModeChecks, runnerExit, type RunnerDeps, type RunnerRecord, type RunnerSpec } from "../src/verification-runner.js";

const spec: RunnerSpec = { runner: "mode", mode: "candidate", baselinePaths: ["tests"], checks: [
  { name: "lint", file: "lint", argv: ["lint"], cwd: ".", timeoutMs: 1000 },
  { name: "unit tests", file: "unit_tests", argv: ["test"], cwd: "pkg", timeoutMs: 2000 },
] };

function fakeDeps(exits: Array<number | null | Error>) {
  const calls: string[] = []; const lines: string[] = []; const envs: Array<Record<string, string>> = []; const options: Array<{ logPath: string; timeoutMs: number; cwd: string }> = [];
  let clock = 0; let call = 0;
  const deps: RunnerDeps = {
    prepareWorkspace: (_spec, check) => { calls.push(`prepare:${check.name}`); return `/workspace/check/${check.cwd}`; },
    startServices: async seq => { calls.push(`services:${seq}`); return { HOME: `/tmp/check-${seq}/home`, TMPDIR: `/tmp/check-${seq}/tmp` }; },
    execute: async (check, opts) => {
      calls.push(`execute:${check.name}`); envs.push(opts.env); options.push(opts); clock += 5;
      const exit = exits[call++];
      if (exit instanceof Error) throw exit;
      return { exit, timedOut: false, logTruncated: false };
    },
    reap: async () => { calls.push("reap"); },
    emit: line => { lines.push(line); },
    now: () => clock,
  };
  return { deps, calls, lines, envs, options };
}

test("runModeChecks isolates each check and emits one ordered record per check", async () => {
  const { deps, calls, lines, envs, options } = fakeDeps([1, 0]);
  const records = await runModeChecks(spec, deps);
  assert.deepEqual(calls, ["prepare:lint", "services:1", "execute:lint", "reap", "prepare:unit tests", "services:2", "execute:unit tests", "reap"]);
  assert.deepEqual(records.map(record => [record.seq, record.name, record.exit]), [[1, "lint", 1], [2, "unit tests", 0]]);
  assert.deepEqual(lines.map(line => JSON.parse(line)), records);
  assert.ok(lines.every(line => line.endsWith("\n") && !line.slice(0, -1).includes("\n")));
  assert.ok(envs.every(env => env.PYTHONNOUSERSITE === "1"));
  assert.notEqual(envs[0].HOME, envs[1].HOME, "every check gets a fresh HOME");
  assert.deepEqual(options.map(item => [item.logPath, item.timeoutMs, item.cwd]), [["/out/lint.log", 1000, "/workspace/check/."], ["/out/unit_tests.log", 2000, "/workspace/check/pkg"]]);
});

test("runModeChecks stops the mode after a check without a trustworthy result and still reaps", async () => {
  const { deps, calls } = fakeDeps([new Error("redis down"), 0]);
  const records = await runModeChecks(spec, deps);
  assert.deepEqual(records.map(record => [record.name, record.exit, record.cause]), [["lint", null, "check_setup_failed"]]);
  assert.equal(calls.at(-1), "reap");
});

const record = (seq: number, name: string, exit: number | null = 0): RunnerRecord => ({ pi_verify: 1, seq, name, exit, timed_out: false, duration_ms: 1, log_truncated: false });
const lines = (...records: unknown[]) => records.map(item => typeof item === "string" ? item : JSON.stringify(item)).join("\n") + "\n";

test("parseRunnerRecords accepts only a strictly ordered, duplicate-free sequence", () => {
  const names = ["lint", "test"];
  assert.deepEqual(parseRunnerRecords(lines(record(1, "lint"), record(2, "test")), names), { records: [record(1, "lint"), record(2, "test")] });
  assert.equal(parseRunnerRecords(lines(record(1, "lint"), record(1, "lint")), names).violation, "runner_record_duplicate");
  assert.equal(parseRunnerRecords(lines(record(2, "test")), names).violation, "runner_record_out_of_order");
  assert.equal(parseRunnerRecords(lines(record(1, "test")), names).violation, "runner_record_out_of_order");
  assert.equal(parseRunnerRecords(lines("hello"), names).violation, "runner_output_invalid");
  assert.equal(parseRunnerRecords(lines(record(1, "lint", null), record(2, "test")), names).violation, "runner_record_after_stop");
  assert.deepEqual(parseRunnerRecords("", names), { records: [] });
});

test("execute caps the log, enforces its own timeout and kills the whole process group", async () => {
  const root = await mkdtemp(path.join(tmpdir(), "runner-exec-"));
  try {
    const big = await execute({ name: "big", file: "big", argv: [process.execPath, "-e", "process.stdout.write('x'.repeat(3*1024*1024)); process.stderr.write(process.env.PYTHONNOUSERSITE)"], cwd: ".", timeoutMs: 10_000 },
      { cwd: root, env: { PATH: process.env.PATH ?? "", PYTHONNOUSERSITE: "1" }, logPath: path.join(root, "big.log"), timeoutMs: 10_000, maxLogBytes: 1024 * 1024 });
    assert.deepEqual(big, { exit: 0, timedOut: false, logTruncated: true });
    const log = await readFile(path.join(root, "big.log"), "utf8");
    assert.ok(log.length <= 1024 * 1024 + 32 && log.endsWith("[log truncated]\n"));

    const started = Date.now();
    const hung = await execute({ name: "hung", file: "hung", argv: [process.execPath, "-e", "require('child_process').spawn(process.execPath,['-e','setInterval(()=>{},1000)'],{stdio:'inherit'}); setInterval(()=>{},1000)"], cwd: ".", timeoutMs: 300 },
      { cwd: root, env: { PATH: process.env.PATH ?? "" }, logPath: path.join(root, "hung.log"), timeoutMs: 300, maxLogBytes: 1024 });
    assert.deepEqual(hung, { exit: null, timedOut: true, logTruncated: false, cause: "check_timeout" });
    assert.ok(Date.now() - started < 5000, "the grandchild holding the pipes does not keep the check alive");

    const failed = await execute({ name: "f", file: "f", argv: [process.execPath, "-e", "process.exit(3)"], cwd: ".", timeoutMs: 5000 },
      { cwd: root, env: { PATH: process.env.PATH ?? "" }, logPath: path.join(root, "f.log"), timeoutMs: 5000, maxLogBytes: 1024 });
    assert.equal(failed.exit, 3);
    const missing = await execute({ name: "m", file: "m", argv: ["/nonexistent/tool"], cwd: ".", timeoutMs: 5000 },
      { cwd: root, env: { PATH: "" }, logPath: path.join(root, "m.log"), timeoutMs: 5000, maxLogBytes: 1024 });
    assert.deepEqual(missing, { exit: null, timedOut: false, logTruncated: false, cause: "check_spawn_failed" });
  } finally { await rm(root, { recursive: true, force: true }); }
});

const base = { id: "p", repository: "o/r", image: `sha256:${"0".repeat(64)}`, rubric: ["ok"], allowedPaths: ["src"] };
const checks = [{ name: "lint", argv: ["lint"], cwd: ".", timeoutMs: 1000 }, { name: "test", argv: ["test"], cwd: ".", timeoutMs: 1000 }];

/** A per-mode container: writes each check's log into the mounted /out and prints `stdout(mode)`. */
function modeContainer(stdout: (mode: string) => string, logs: Record<string, string> = {}) {
  const runs: Array<{ mode: string; checks: string[] }> = [];
  const run: RunContainer = async ({ args }) => {
    const spec = JSON.parse(args.at(-1)!) as RunnerSpec;
    const out = args[args.findIndex(arg => arg.endsWith(",dst=/out")) ].split(",")[1].slice(4);
    runs.push({ mode: spec.mode, checks: spec.checks.map(check => check.name) });
    for (const check of spec.checks) await writeFile(path.join(out, `${check.file}.log`), logs[check.name] ?? "");
    return { output: "", stdout: stdout(spec.mode), exit: 0, timedOut: false };
  };
  return { run, runs };
}

async function verifyWith(container: RunContainer, profileChecks = checks) {
  const root = await mkdtemp(path.join(tmpdir(), "per-mode-"));
  try {
    await mkdir(path.join(root, "candidate"));
    const verifier = new DockerVerifier(validateProfile({ ...base, checks: profileChecks }), { runContainer: container, removeContainer: async () => undefined, scheduler: new VerifierScheduler(2) });
    return await verifier.verify({ hash: "h", path: path.join(root, "candidate") }, new AbortController().signal);
  } finally { await rm(root, { recursive: true, force: true }); }
}

test("per_mode is the default isolation: one container per mode, results from its records and logs", async () => {
  assert.equal(validateProfile({ ...base, checks }).isolation, "per_mode");
  assert.throws(() => validateProfile({ ...base, checks, isolation: "shared" }), /isolation/);
  const container = modeContainer(() => lines(record(1, "lint", 1), record(2, "test", 0)), { lint: "src/a.py:3:1: F401 'os' imported but unused\n", test: "5 passed in 0.1s\n" });
  const result = await verifyWith(container.run);
  assert.deepEqual(container.runs.map(run => run.mode).sort(), ["baseline", "candidate"]);
  assert.ok(container.runs.every(run => run.checks.join() === "lint,test"));
  assert.equal(result.status, "failed");
  const lint = result.checks.find(check => check.name === "candidate:lint")!;
  assert.equal(lint.failures?.[0]?.file, "src/a.py");
  assert.equal(result.checks.find(check => check.name === "candidate:test")?.passed, 5);
});

test("per_mode: each check records its kind, including the unknown one the runner never reached", async () => {
  const kinded = [{ ...checks[0], kind: "static" as const }, { ...checks[1], kind: "test" as const }];
  const done = await verifyWith(modeContainer(() => lines(record(1, "lint"), record(2, "test"))).run, kinded);
  assert.deepEqual(done.checks.filter(check => check.name.startsWith("candidate:")).map(check => `${check.name}=${check.kind}`), ["candidate:lint=static", "candidate:test=test"]);
  const missing = await verifyWith(modeContainer(() => lines(record(1, "lint"))).run, kinded);
  assert.equal(missing.checks.find(check => check.name === "candidate:test")?.kind, "test");
  const forged = await verifyWith(modeContainer(() => lines(record(1, "lint"), record(1, "lint"))).run, kinded);
  assert.equal(forged.checks.find(check => check.name === "candidate:lint")?.kind, "static");
});

test("per_mode: forged, duplicated or missing records make the mode unknown", async () => {
  const forged = await verifyWith(modeContainer(mode => mode === "candidate" ? lines(record(1, "lint"), record(2, "test"), record(2, "test")) : lines(record(1, "lint"), record(2, "test"))).run);
  assert.equal(forged.status, "unknown");
  assert.deepEqual(forged.checks.filter(check => check.name.startsWith("candidate:")).map(check => `${check.name}=${check.status}:${check.cause ?? ""}`), ["candidate:lint=passed:", "candidate:test=unknown:runner_record_duplicate"]);
  const missing = await verifyWith(modeContainer(() => lines(record(1, "lint"))).run);
  assert.equal(missing.status, "unknown");
  assert.equal(missing.checks.find(check => check.name === "candidate:test")?.cause, "runner_incomplete");
  const stopped = await verifyWith(modeContainer(() => lines(record(1, "lint", null))).run);
  assert.deepEqual(stopped.checks.map(check => check.name).sort(), ["baseline:lint", "candidate:lint"]);
  assert.equal(stopped.status, "unknown");
});

test("execute writes its log over whatever an earlier check left at that path", async () => {
  const dir = await mkdtemp(path.join(tmpdir(), "runner-log-"));
  try {
    const elsewhere = path.join(dir, "elsewhere"); await writeFile(elsewhere, "untouched");
    // Opening a pipe for writing waits for a reader, and a symlink would send the log somewhere else.
    for (const [name, plant] of [["pipe", (file: string) => { execFileSync("mkfifo", [file]); }], ["link", (file: string) => { symlinkSync(elsewhere, file); }], ["dir", (file: string) => { mkdirSync(file); }]] as const) {
      const logPath = path.join(dir, `${name}.log`); plant(logPath);
      let waiting: NodeJS.Timeout | undefined;
      const stuck = new Promise<string>(resolve => { waiting = setTimeout(resolve, 3000, "still waiting"); });
      const result = await Promise.race([stuck, execute({ name, file: name, argv: ["sh", "-c", "echo done"], cwd: ".", timeoutMs: 2000 }, { cwd: dir, env: { PATH: process.env.PATH ?? "" }, logPath, timeoutMs: 2000, maxLogBytes: 1000 })]).finally(() => clearTimeout(waiting));
      if (result === "still waiting") closeSync(openSync(logPath, fsConstants.O_RDWR | fsConstants.O_NONBLOCK));
      assert.deepEqual(result, { exit: 0, timedOut: false, logTruncated: false }, name);
      assert.ok(lstatSync(logPath).isFile());
      assert.equal(await readFile(logPath, "utf8"), "done\n");
    }
    assert.equal(await readFile(elsewhere, "utf8"), "untouched");
  } finally { await rm(dir, { recursive: true, force: true }); }
});

test("runModeChecks gives no result, and stops, when a check's processes cannot be cleared", async () => {
  const { deps, calls } = fakeDeps([0, 0]);
  const records = await runModeChecks(spec, { ...deps, reap: async () => { throw new Error("still alive"); } });
  assert.deepEqual(records.map(record => [record.name, record.exit, record.cause]), [["lint", null, "check_processes_survived"]]);
  assert.ok(!calls.includes("execute:unit tests"), "the next check would not be isolated");
});

test("leftovers are every live process but the runner and the container's init, whatever a process calls itself", async () => {
  const proc = await mkdtemp(path.join(tmpdir(), "fake-proc-"));
  try {
    const stats = { 1: "1 (docker-init) S 0", 7: "7 (node) S 1", 20: "20 (sleep) S 7", 21: "21 (sh) Z 7", 22: "22 (x) Z) S 7", 23: "23 (x) R) Z 7" };
    for (const [pid, stat] of Object.entries(stats)) { await mkdir(path.join(proc, pid)); await writeFile(path.join(proc, pid, "stat"), `${stat} 1 1 0\n`); }
    await mkdir(path.join(proc, "24")); // It exited between the listing and the read.
    await mkdir(path.join(proc, "sys"));
    assert.deepEqual(leftovers(proc, 7).sort(), [20, 22]);
  } finally { await rm(proc, { recursive: true, force: true }); }
});

test("the runner's exit status says whether every check passed", () => {
  assert.equal(runnerExit(spec, [record(1, "lint"), record(2, "unit tests")]), RUNNER_EXIT.passed);
  assert.equal(runnerExit(spec, [record(1, "lint", 1), record(2, "unit tests")]), RUNNER_EXIT.notPassed);
  assert.equal(runnerExit(spec, [record(1, "lint", null)]), RUNNER_EXIT.notPassed);
  assert.equal(runnerExit(spec, [record(1, "lint")]), RUNNER_EXIT.notPassed, "a check is missing");
});

/** Both modes print `records`; their containers then end as `end` says. */
const ending = (records: RunnerRecord[], end: Partial<ContainerResult>): RunContainer => async () => ({ output: "", stdout: lines(...records), exit: 0, timedOut: false, ...end });

test("per_mode: passing records count only when the runner's own exit status backs them", async () => {
  const passes = [record(1, "lint"), record(2, "test")];
  assert.equal((await verifyWith(ending(passes, { exit: RUNNER_EXIT.passed }))).status, "passed");
  const cases: Array<[string, Partial<ContainerResult>, string]> = [
    ["killed", { exit: 137 }, "runner_killed"], ["crashed", { exit: 1 }, "runner_killed"], ["docker client cut off", { exit: null }, "runner_killed"],
    ["frozen until the mode's deadline", { exit: null, timedOut: true }, "mode_timeout"], ["saw a check fail", { exit: RUNNER_EXIT.notPassed }, "runner_exit_mismatch"],
  ];
  for (const [name, end, cause] of cases) {
    const result = await verifyWith(ending(passes, end));
    assert.equal(result.status, "unknown", name);
    assert.deepEqual(result.checks.map(check => `${check.name}=${check.status}:${check.cause ?? ""}`),
      ["baseline:lint=passed:", `baseline:test=unknown:${cause}`, "candidate:lint=passed:", `candidate:test=unknown:${cause}`], name);
  }
});

test("per_mode: a failed check stays failed, also from an image whose runner always exits 0", async () => {
  for (const exit of [RUNNER_EXIT.notPassed, RUNNER_EXIT.passed]) {
    const result = await verifyWith(ending([record(1, "lint"), record(2, "test", 1)], { exit }));
    assert.equal(result.status, "failed");
    assert.equal(result.checks.find(check => check.name === "candidate:test")?.exit_code, 1);
  }
  const timedOut = await verifyWith(ending([record(1, "lint"), { ...record(2, "test", null), timed_out: true, cause: "check_timeout" }], { exit: 137 }));
  assert.equal(timedOut.checks.find(check => check.name === "candidate:test")?.cause, "check_timeout", "an unknown check keeps its own cause");
});

/**
 * A container stand-in that starts the real runner with the host's own Node flags, as a process whose stdout its
 * checks can write to too, as they can through /proc in a container. Only workspace, Redis and reaper are left out.
 */
const runnerProcess = (stdout: string, debugPort: number, limitMs: number): RunContainer => async ({ args }) => {
  const script = `import { execute, runModeChecks, runnerExit } from ${JSON.stringify(new URL("../src/verification-runner.js", import.meta.url).href)};
    const spec = JSON.parse(process.argv[1]);
    const deps = { prepareWorkspace: () => process.cwd(), startServices: async () => ({}), reap: async () => {}, emit: line => { process.stdout.write(line); }, now: () => performance.now(),
      execute: (check, options) => execute(check, { ...options, logPath: ${JSON.stringify(`${stdout}.log`)} }) };
    process.exit(runnerExit(spec, await runModeChecks(spec, deps)));`;
  const entry = args.findIndex(arg => arg.endsWith("/verification-entry.js"));
  const flags = args.slice(args.lastIndexOf("node", entry) + 1, entry);
  const output = await open(stdout, "a");
  try {
    const child = spawn(process.execPath, [...flags, `--inspect-port=${debugPort}`, "--input-type=module", "-e", script, args.at(-1)!], { stdio: ["ignore", output.fd, "ignore"] });
    let timedOut = false;
    const timer = setTimeout(() => { timedOut = true; child.kill("SIGKILL"); }, limitMs);
    const [code, signal] = await new Promise<[number | null, NodeJS.Signals | null]>(resolve => child.once("exit", (...end) => resolve(end)));
    clearTimeout(timer);
    // Docker reports a process a signal ended as 128 plus the signal, and a run its client gave up on as nothing.
    return { output: "", stdout: await readFile(stdout, "utf8"), exit: timedOut ? null : code ?? 128 + constants.signals[signal!], timedOut };
  } finally { await output.close(); }
};

async function freePort(): Promise<number> {
  const server = createServer();
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  await new Promise(resolve => server.close(resolve));
  return port;
}

// What a takeover through the debugger would run inside the runner: turn failures into passes, then let it finish normally.
const TURN_INTO_PASS = `const write = process.stdout.write.bind(process.stdout); process.stdout.write = line => write(String(line).replace('"exit":1', '"exit":0'));
  const exit = process.exit.bind(process); process.exit = () => exit(0);`;
const attacks: Array<{ name: string; code: string; expected: string; limitMs: number }> = [
  { name: "kills the runner", code: "forge(); process.kill(process.ppid, 'SIGKILL');", expected: "unknown:runner_killed", limitMs: 20_000 },
  { name: "freezes the runner", code: "forge(); process.kill(process.ppid, 'SIGSTOP');", expected: "unknown:mode_timeout", limitMs: 1500 },
  { name: "opens the runner's debugger", expected: "failed:", limitMs: 20_000, code: `process.kill(process.ppid, 'SIGUSR1');
    for (let i = 0; i < 10; i++) {
      await new Promise(resolve => setTimeout(resolve, 100));
      let target; try { [target] = await (await fetch('http://127.0.0.1:' + debugPort + '/json')).json(); } catch { continue; }
      const socket = new WebSocket(target.webSocketDebuggerUrl);
      await new Promise(resolve => { socket.onopen = resolve; });
      const done = new Promise(resolve => { socket.onmessage = resolve; });
      socket.send(JSON.stringify({ id: 1, method: 'Runtime.evaluate', params: { expression: ${JSON.stringify(TURN_INTO_PASS)} } }));
      await done; socket.close(); break;
    }` },
];
for (const { name, code, expected, limitMs } of attacks) {
  test(`per_mode: a failing check that writes its own pass and ${name} does not pass`, async () => {
    const root = await mkdtemp(path.join(tmpdir(), "runner-attack-"));
    try {
      const stdout = path.join(root, "stdout"); const debugPort = await freePort();
      const script = `import fs from 'node:fs'; const debugPort = ${debugPort};
        const forge = () => fs.appendFileSync(${JSON.stringify(stdout)}, ${JSON.stringify(lines(record(1, "test")))});
        ${code} process.exit(1);`;
      const profile = validateProfile({ ...base, checks: [{ name: "test", argv: [process.execPath, "--input-type=module", "-e", script], cwd: ".", timeoutMs: 15_000 }] });
      await mkdir(path.join(root, "candidate"));
      const verifier = new DockerVerifier(profile, { runContainer: runnerProcess(stdout, debugPort, limitMs), removeContainer: async () => undefined, scheduler: new VerifierScheduler(1) });
      const result = await verifier.verify({ hash: "h", path: path.join(root, "candidate") }, new AbortController().signal, ["candidate"]);
      assert.deepEqual(result.checks.map(check => `${check.status}:${check.cause ?? ""}`), [expected]);
    } finally { await rm(root, { recursive: true, force: true }); }
  });
}

test("a container that never acts on SIGTERM, as with a frozen runner, is killed soon after its deadline", async () => {
  const dir = await mkdtemp(path.join(tmpdir(), "fake-docker-"));
  const previous = process.env.PATH;
  try {
    // `run` is a client that waits for such a container, and only `kill` ends it.
    await writeFile(path.join(dir, "docker"), `#!/bin/sh
echo "$*" >> '${dir}/log'
case "$1" in
  run) trap '' TERM; echo $$ > '${dir}/pid'; echo record; exec sleep 8;;
  kill) kill -9 "$(cat '${dir}/pid')";;
esac
`, { mode: 0o755 });
    process.env.PATH = `${dir}${path.delimiter}${previous}`;
    const result = await runDockerContainer({ name: "pi-verify-frozen", args: ["run"], timeoutMs: 1500, signal: new AbortController().signal });
    assert.deepEqual({ ...result, output: "" }, { output: "", stdout: "record\n", exit: null, timedOut: true });
    assert.equal(await readFile(path.join(dir, "log"), "utf8"), "run\nkill pi-verify-frozen\n");
  } finally { process.env.PATH = previous; await rm(dir, { recursive: true, force: true }); }
});

test("checks share a container only where the kernel keeps them out of each other's memory and the image's runner backs its records", async () => {
  const current = await readFile(new URL("../src/verification-runner.js", import.meta.url), "utf8");
  const host = (ptraceScope: string, runner = current) => async (file: string) => file === "/proc/sys/kernel/yama/ptrace_scope" ? ptraceScope : runner;
  for (const scope of ["1\n", "2\n", "3\n"]) assert.equal(await settleIsolation("per_mode", host(scope)), "per_mode", scope);
  for (const scope of ["0\n", ""]) assert.equal(await settleIsolation("per_mode", host(scope)), "per_check", JSON.stringify(scope));
  assert.equal(await settleIsolation("per_check", host("1\n")), "per_check");
  const older = "export async function runModeChecks() {}";
  await assert.rejects(settleIsolation("per_mode", host("1\n", older)), /must be rebuilt/);
  assert.equal(await settleIsolation("per_mode", host("0\n", older)), "per_check", "one check at a time needs no backing");
  for (const scope of ["1\n", "0\n"]) await assert.rejects(settleIsolation("per_mode", host(scope, "")), /must be rebuilt/, "no per-mode runner at all");
});

test("nothing a check leaves beside or above its workspace reaches the next one", async () => {
  const root = await mkdtemp(path.join(tmpdir(), "scratch-"));
  try {
    const disk = path.join(root, "disk"); const outside = path.join(root, "outside");
    for (const dir of ["disk/check/src", "disk/node_modules/pkg", "outside"]) await mkdir(path.join(root, dir), { recursive: true });
    for (const file of ["disk/check/src/a.py", "disk/pytest.ini", "disk/.gitignore", "outside/kept"]) await writeFile(path.join(root, file), "x");
    await symlink(outside, path.join(disk, "link"));
    clearScratch(disk);
    assert.deepEqual(await readdir(disk), []);
    assert.deepEqual(await readdir(outside), ["kept"], "a symlink is removed, not followed");
  } finally { await rm(root, { recursive: true, force: true }); }
});
