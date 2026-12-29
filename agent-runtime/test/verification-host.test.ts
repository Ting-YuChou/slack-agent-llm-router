import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { closeSync, constants, existsSync, openSync } from "node:fs";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { test, type TestContext } from "node:test";

import { verifiableProfile } from "../src/server.js";
import { DockerVerifier, runDockerContainer, validateProfile, VerifierScheduler, type RunContainer } from "../src/verification.js";

const base = { id: "p", repository: "o/r", image: `sha256:${"0".repeat(64)}`, rubric: ["ok"], allowedPaths: ["src"] };
const signal = () => new AbortController().signal;

async function temporary(t: TestContext, name: string): Promise<string> {
  const dir = await mkdtemp(path.join(tmpdir(), name));
  t.after(() => rm(dir, { recursive: true, force: true }));
  return dir;
}

/** Puts a `docker` made of this shell script first on PATH; $LOG is a file for the script to write to. */
async function fakeDocker(t: TestContext, script: string): Promise<string> {
  const dir = await temporary(t, "fake-docker-");
  const log = path.join(dir, "log");
  await writeFile(path.join(dir, "docker"), `#!/bin/sh\nLOG='${log}'\nPID='${dir}/pid'\n${script}\n`, { mode: 0o755 });
  const previous = process.env.PATH;
  process.env.PATH = `${dir}${path.delimiter}${previous}`;
  t.after(() => { process.env.PATH = previous; });
  return log;
}

/** Stops the run once its container is up, however long this machine takes to get there. */
async function abortOnceRunning(log: string, controller: AbortController): Promise<number> {
  while (!existsSync(path.join(path.dirname(log), "pid"))) await new Promise(resolve => setTimeout(resolve, 20));
  controller.abort(new Error("stopped"));
  return Date.now();
}

async function candidateIn(t: TestContext) {
  const root = await temporary(t, "verify-host-");
  await mkdir(path.join(root, "candidate"));
  return { hash: "h", path: path.join(root, "candidate") };
}

for (const [isolation, file] of [["per_mode", "t.log"], ["per_mode", "t.report"], ["per_check", "t.report"]] as const) {
  test(`${isolation}: a named pipe left as ${file} is not waited for`, async t => {
    const profile = validateProfile({ ...base, isolation, checks: [{ name: "t", argv: ["t", "{report}"], cwd: ".", timeoutMs: 1000, report: { format: "junit" } }] });
    let pipe = "";
    // The check failed and left a pipe that nothing will ever write to.
    const runContainer: RunContainer = async ({ args }) => {
      pipe = path.join(args.find(arg => arg.endsWith(",dst=/out"))!.split(",")[1]!.slice("src=".length), file);
      execFileSync("mkfifo", [pipe]);
      const record = { pi_verify: 1, seq: 1, name: "t", exit: 1, timed_out: false, duration_ms: 1, log_truncated: false };
      return isolation === "per_mode" ? { output: "", stdout: `${JSON.stringify(record)}\n`, exit: 10, timedOut: false } : { output: "", exit: 1, timedOut: false };
    };
    const verifier = new DockerVerifier(profile, { runContainer, removeContainer: async () => undefined, scheduler: new VerifierScheduler(1) });
    let waiting: NodeJS.Timeout | undefined;
    const stuck = new Promise<string>(resolve => { waiting = setTimeout(resolve, 3000, "still waiting"); });
    try {
      const result = await Promise.race([verifier.verify(await candidateIn(t), signal(), ["candidate"]), stuck]);
      assert.notEqual(result, "still waiting");
      assert.deepEqual((result as Exclude<typeof result, string>).checks.map(check => check.status), ["failed"]);
    } finally {
      clearTimeout(waiting);
      // Opening the other end lets a reader that did wait go on, so a failure here does not hang the suite.
      if (existsSync(pipe)) closeSync(openSync(pipe, constants.O_RDWR | constants.O_NONBLOCK));
    }
  });
}

test("per_check: a passing check stays passed when it prints a lot or its container is slow to start", async t => {
  // `loud` prints 9 MiB; `slow` is a check within its own limit whose container took 1.2 s to get going.
  await fakeDocker(t, `for last; do :; done
[ "$1" = run ] || exit 0
case "$last" in
  *'"name":"loud"'*) head -c 9437184 /dev/zero | tr '\\0' x;;
  *'"name":"slow"'*) sleep 1.5;;
  *'"name":"fails"'*) head -c 9437184 /dev/zero | tr '\\0' x; exit 3;;
esac`);
  const profile = validateProfile({ ...base, isolation: "per_check", checks: ["loud", "slow", "fails"].map(name => ({ name, argv: [name], cwd: ".", timeoutMs: 1000 })) });
  const candidate = await candidateIn(t);
  const result = await new DockerVerifier(profile, { scheduler: new VerifierScheduler(1) }).verify(candidate, signal(), ["candidate"]);
  assert.deepEqual(result.checks.map(check => [check.name, check.status, check.exit_code, check.cause]), [["candidate:loud", "passed", 0, undefined], ["candidate:slow", "passed", 0, undefined], ["candidate:fails", "failed", 3, undefined]]);
  assert.ok(await readFile(result.checks[0]!.artifact!, "utf8") === `${"x".repeat(8 * 1024 * 1024)}\n[log truncated]\n`, "the start of the output is kept, up to the size per_mode keeps");
});

test("a check that runs on past its limit is still ended, and is not a pass", async t => {
  await fakeDocker(t, `[ "$1" = run ] || exit 0\nexec sleep 20`);
  const started = Date.now();
  // What a container run gets: here the deadline itself, so the test need not wait out a check's start-up allowance.
  const result = await runDockerContainer({ name: "n", args: ["run"], timeoutMs: 1500, signal: signal() });
  assert.deepEqual(result, { output: "", stdout: "", exit: null, timedOut: true });
  assert.ok(Date.now() - started < 5000);
});

test("docker kill is repeated until the container is gone", async t => {
  const log = await fakeDocker(t, `echo "$1" >> "$LOG"
case "$1" in
  run) trap '' TERM; echo $$ > "$PID.new"; mv "$PID.new" "$PID"; exec sleep 20;;
  kill) [ "$(grep -c kill "$LOG")" -ge 2 ] || exit 1; kill -9 "$(cat "$PID")";;
esac`);
  const started = Date.now();
  const result = await runDockerContainer({ name: "n", args: ["run"], timeoutMs: 1500, signal: signal() });
  assert.equal(result.timedOut, true);
  assert.ok(Date.now() - started < 10_000, "the first kill failed; the second one ended it");
  assert.equal(await readFile(log, "utf8"), "run\nkill\nkill\n");
});

test("a container Docker cannot end does not hold the verifier for ever", async t => {
  await fakeDocker(t, `trap '' TERM\n[ "$1" = run ] || exit 1\nexec sleep 30`);
  const started = Date.now();
  const result = await runDockerContainer({ name: "n", args: ["run"], timeoutMs: 1500, signal: signal() });
  assert.deepEqual([result.exit, result.timedOut], [null, true]);
  assert.ok(Date.now() - started < 15_000);
});

test("stopping a run returns at once and still ends its container", async t => {
  const log = await fakeDocker(t, `echo "$1" >> "$LOG"
case "$1" in
  run) trap '' TERM; echo $$ > "$PID.new"; mv "$PID.new" "$PID"; exec sleep 20;;
  kill) [ "$(grep -c kill "$LOG")" -ge 2 ] || exit 1; kill -9 "$(cat "$PID")";;
esac`);
  const controller = new AbortController();
  const [stopped, result] = await Promise.all([abortOnceRunning(log, controller), runDockerContainer({ name: "n", args: ["run"], timeoutMs: 60_000, signal: controller.signal })]);
  assert.deepEqual([result.exit, result.timedOut], [null, false]);
  assert.ok(Date.now() - stopped < 1000, "the caller removes the container itself, so it need not wait for the kill");
  for (let round = 0; round < 100 && (await readFile(log, "utf8")).split("kill").length < 3; round++) await new Promise(resolve => setTimeout(resolve, 50));
  assert.equal(await readFile(log, "utf8"), "run\nkill\nkill\n", "a kill that failed is repeated");
});

test("starting, killing and removing a container all talk to the same Docker", async t => {
  const log = await fakeDocker(t, `echo "$1 [$DOCKER_HOST] [$DOCKER_CONTEXT]" >> "$LOG"
case "$1" in
  run) trap '' TERM; echo $$ > "$PID.new"; mv "$PID.new" "$PID"; exec sleep 20;;
  kill) kill -9 "$(cat "$PID")";;
esac`);
  const saved = [process.env.DOCKER_HOST, process.env.DOCKER_CONTEXT];
  Object.assign(process.env, { DOCKER_HOST: "tcp://elsewhere:2375", DOCKER_CONTEXT: "elsewhere" });
  try {
    const controller = new AbortController();
    const profile = validateProfile({ ...base, checks: [{ name: "t", argv: ["t"], cwd: ".", timeoutMs: 1000 }] });
    const verifying = new DockerVerifier(profile, { scheduler: new VerifierScheduler(1) }).verify(await candidateIn(t), controller.signal, ["candidate"]);
    await Promise.all([abortOnceRunning(log, controller), assert.rejects(verifying, /stopped/)]);
  } finally {
    for (const [index, key] of ["DOCKER_HOST", "DOCKER_CONTEXT"].entries()) { if (saved[index] === undefined) delete process.env[key]; else process.env[key] = saved[index]; }
  }
  // A stopped run is killed and removed at the same time, so either may come first.
  assert.deepEqual((await readFile(log, "utf8")).trim().split("\n").sort(), ["kill [] []", "rm [] []", "run [] []"]);
});

/** Answers the runtime's start-up questions about an image: `scope` is what \`cat ptrace_scope\` does. */
const imageDocker = (scope: string, more = "") => `echo "$1 [$DOCKER_HOST]" >> "$LOG"
for last; do :; done
${more}
case "$1 $last" in
  image*) echo sha256:0;;
  *ptrace_scope) ${scope};;
  *verification-runner.js) echo 'export const RUNNER_EXIT = {};';;
  *) echo 'some file';;
esac`;
const profiled = (isolation?: "per_mode" | "per_check") => validateProfile({ ...base, ...(isolation ? { isolation } : {}), checks: [{ name: "t", argv: ["t"], cwd: ".", timeoutMs: 1000 }] });

test("the runtime verifies with the isolation its Docker host allows", async t => {
  for (const [scope, isolation] of [["echo 1", "per_mode"], ["echo 0", "per_check"], ["echo 'cat: No such file or directory' >&2; exit 1", "per_check"]] as const) {
    await fakeDocker(t, imageDocker(scope));
    assert.equal((await verifiableProfile(profiled())).isolation, isolation, scope);
  }
});

test("a Docker that cannot answer stops the start, and is not taken for an unsafe host or an old image", async t => {
  await fakeDocker(t, imageDocker("echo 'docker: Error response from daemon: too many requests.' >&2; exit 125"));
  await assert.rejects(verifiableProfile(profiled()), /Docker could not read \/proc\/sys\/kernel\/yama\/ptrace_scope.*too many requests/);
  await fakeDocker(t, imageDocker("echo 1", `case "$last" in *verification-runner.js) echo 'docker: Error response from daemon: too many requests.' >&2; exit 125;; esac`));
  await assert.rejects(verifiableProfile(profiled()), /Docker could not read .*verification-runner\.js/);
});

test("the start-up questions go to the Docker the checks will run on", async t => {
  const log = await fakeDocker(t, imageDocker("echo 1"));
  const saved = process.env.DOCKER_HOST;
  process.env.DOCKER_HOST = "tcp://elsewhere:2375";
  try { await verifiableProfile(profiled()); }
  finally { if (saved === undefined) delete process.env.DOCKER_HOST; else process.env.DOCKER_HOST = saved; }
  assert.deepEqual([...new Set((await readFile(log, "utf8")).trim().split("\n"))], ["image []", "run []"]);
});
