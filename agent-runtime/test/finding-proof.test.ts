import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, realpath, rm, symlink, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { pathToFileURL } from "node:url";

import { MAX_REPRO_FILE_BYTES, MAX_REPROS, REPRO_OVERHEAD_MS, REPRO_RESERVE_MS, REPRO_TIMEOUT_MS, type Repro, type ReproOutcome, type ReproRun } from "../src/finding-proof.js";
import { verifyGradeEvidence } from "../src/grade-evidence.js";
import { QualityGate, validateGrade, type GateInput, type Grade, type GraderSampling } from "../src/quality-gate.js";
import { DockerVerifier, VerifierScheduler, validateProfile, type RunContainer } from "../src/verification.js";
import { writeNewFiles, type RunnerSpec } from "../src/verification-runner.js";

const HASH = "hash";
const RUBRIC = ["correct"];
const evidenced = [{ id: "correct", passed: true, evidence: "src/app.py:1 defines add" }];
const unmet = [{ id: "correct", passed: false }];
const REPRO_TEST = "from src.app import add\n\ndef test_add():\n    assert add(2, 2) == 4, 'add(2, 2) should be 4'\n";
const repro = (overrides: Partial<Repro> = {}): Repro => ({
  argv: ["python", "-m", "pytest", "-q", "tests/test_repro_add.py"], file: { path: "tests/test_repro_add.py", content: REPRO_TEST },
  expect: "add(2, 2) should be 4", ...overrides,
});
const bug = (overrides: Record<string, unknown> = {}) => ({ path: "src/app.py", line: 3, severity: "error", reason: "subtracts instead of adds", repro: repro(), ...overrides });
const needsChanges = (findings: unknown[], overrides: Record<string, unknown> = {}) => ({ status: "needs_changes", candidate_hash: HASH, criteria: evidenced, findings, ...overrides });
const passing = { status: "passed", candidate_hash: HASH, criteria: evidenced, findings: [] };
const FAILED = "F\n=================== FAILURES ===================\nE   AssertionError: add(2, 2) should be 4\n1 failed in 0.02s\n";

type Outcome = Partial<ReproOutcome> | Error;
/** A gate whose grader plays `grades` in order and whose repro runner answers with `outcomes`; it keeps every run and record. */
function provingGate(options: { grades: unknown[]; outcomes?: Outcome[]; sampling?: GraderSampling; remainingMs?: number; controller?: AbortController; prove?: boolean }) {
  const runs: ReproRun[] = []; const recorded: Array<{ kind: string; payload: any }> = []; let graded = 0;
  const gate = new QualityGate({
    profile: { id: "p", rubric: RUBRIC, maxRepairs: 2, ...(options.sampling ? { grader: options.sampling } : {}) },
    snapshot: async () => ({ hash: HASH, path: "/snapshot" }),
    verify: async () => ({ status: "passed", checks: [] }),
    grade: async () => {
      const next = options.grades[graded++];
      if (next === undefined) throw new Error(`unexpected grader execution ${graded}`);
      return structuredClone(next);
    },
    ...(options.prove === false ? {} : {
      runRepro: async (_candidate: unknown, run: ReproRun) => {
        runs.push(run);
        const next = options.outcomes?.[runs.length - 1] ?? {};
        if (next instanceof Error) throw next;
        return { exit_code: 1, timed_out: false, duration_ms: 1200, output: FAILED, ...next };
      },
    }),
    record: async (kind, payload) => { recorded.push({ kind, payload }); },
  });
  const input: GateInput = { run_id: "r", worktree: "/w", baseline: "a".repeat(40), requirement: "fix add", attempt: 1,
    signal: (options.controller ?? new AbortController()).signal, ...(options.remainingMs !== undefined ? { remainingMs: () => options.remainingMs! } : {}) };
  return { evaluate: () => gate.evaluate(input), runs, graded: () => graded, grade: () => recorded.find(entry => entry.kind === "grade")?.payload as Grade & Record<string, any> };
}

test("an error finding whose repro fails on the candidate blocks, and its file, command and output reach the repair prompt", async () => {
  const gate = provingGate({ grades: [needsChanges([bug()])] });
  const result = await gate.evaluate();
  assert.equal(result.action, "repair");
  assert.equal(result.grade?.status, "needs_changes");
  assert.equal(result.grade?.submitted_status, undefined, "the verdict is the grader's own");
  const [finding] = result.grade!.findings;
  assert.equal(finding?.severity, "error");
  assert.deepEqual({ ...finding?.proof, duration_ms: undefined }, { outcome: "proven", reason: "repro_failed", exit_code: 1, duration_ms: undefined, output: FAILED.trimEnd() });
  assert.equal(gate.runs.length, 1);
  assert.deepEqual({ ...gate.runs[0], id: undefined }, { id: undefined, argv: repro().argv, cwd: ".", file: repro().file, timeoutMs: REPRO_TIMEOUT_MS });
  const prompt = result.repair_prompt ?? "";
  assert.match(prompt, /src\/app\.py:3 \[error\] subtracts instead of adds/);
  assert.ok(prompt.includes("tests/test_repro_add.py"), "the repro file's path");
  assert.ok(prompt.includes("assert add(2, 2) == 4, 'add(2, 2) should be 4'"), "the repro file's content");
  assert.ok(prompt.includes(JSON.stringify(repro().argv)), "the command");
  assert.ok(prompt.includes("E   AssertionError: add(2, 2) should be 4"), "the failing output");
  assert.deepEqual({ ...gate.grade().proof, repro_ms: 0 }, { proven: 1, downgraded: 0, reasons: { repro_failed: 1 }, repro_runs: 1, repro_ms: 0 });
  assert.equal(typeof result.timing?.repro_ms, "number");
});

test("an error finding whose repro passes is downgraded to a warning and the candidate passes with notes", async () => {
  const gate = provingGate({ grades: [needsChanges([bug()])], outcomes: [{ exit_code: 0, output: "1 passed in 0.01s\n" }] });
  const result = await gate.evaluate();
  assert.equal(result.action, "pass");
  assert.equal(result.grade?.status, "passed");
  assert.equal(result.grade?.submitted_status, "needs_changes");
  const [finding] = result.grade!.findings;
  assert.equal(finding?.severity, "warning");
  assert.equal(finding?.proof?.outcome, "downgraded");
  assert.equal(finding?.proof?.reason, "repro_passed");
  assert.equal(finding?.proof?.exit_code, 0);
  // The passed verdict keeps validateGrade's invariants: evidence for every criterion and no blocking finding.
  assert.doesNotThrow(() => validateGrade(result.grade, HASH, RUBRIC));
  assert.deepEqual({ ...gate.grade().proof, repro_ms: 0 }, { proven: 0, downgraded: 1, reasons: { repro_passed: 1 }, repro_runs: 1, repro_ms: 0 });
  assert.equal(gate.grade().status, "passed", "the record holds the verdict after proof");
});

test("a repro that times out is unproven and downgraded", async () => {
  const gate = provingGate({ grades: [needsChanges([bug()])], outcomes: [{ exit_code: null, timed_out: true, cause: "check_timeout", output: FAILED }] });
  const result = await gate.evaluate();
  assert.equal(result.action, "pass");
  assert.equal(result.grade?.findings[0]?.severity, "warning");
  assert.equal(result.grade?.findings[0]?.proof?.reason, "repro_timeout");
  assert.equal(result.grade?.findings[0]?.proof?.cause, "check_timeout");
});

test("a repro that cannot run is unproven, never proven", async () => {
  for (const outcome of [new Error("docker went away"), { exit_code: null, cause: "check_setup_failed" }] as Outcome[]) {
    const gate = provingGate({ grades: [needsChanges([bug()])], outcomes: [outcome] });
    const result = await gate.evaluate();
    assert.equal(result.action, "pass");
    assert.equal(result.grade?.findings[0]?.proof?.reason, "repro_error");
    assert.equal(result.grade?.findings[0]?.proof?.outcome, "downgraded");
    assert.ok(result.grade?.findings[0]?.proof?.cause, "the record says why it could not run");
  }
});

test("a repro that fails without printing its expected text does not prove the finding", async () => {
  const gate = provingGate({ grades: [needsChanges([bug()])], outcomes: [{ exit_code: 2, output: "ImportError: cannot import name 'add' from 'src.app'\n" }] });
  const result = await gate.evaluate();
  assert.equal(result.action, "pass");
  assert.equal(result.grade?.findings[0]?.proof?.reason, "output_mismatch");
  assert.match(result.grade?.findings[0]?.proof?.output ?? "", /ImportError/);
});

test("an error finding without a repro does not block once the gate can run repros", async () => {
  const gate = provingGate({ grades: [needsChanges([bug({ repro: undefined })])] });
  const result = await gate.evaluate();
  assert.equal(result.action, "pass");
  assert.equal(gate.runs.length, 0);
  assert.deepEqual(result.grade?.findings[0]?.proof, { outcome: "downgraded", reason: "no_repro" });
});

test("without a repro runner the gate takes findings as submitted", async () => {
  const gate = provingGate({ grades: [needsChanges([bug()])], prove: false });
  const result = await gate.evaluate();
  assert.equal(result.action, "repair");
  assert.equal(result.grade?.findings[0]?.severity, "error");
  assert.equal(result.grade?.findings[0]?.proof, undefined);
  assert.equal(gate.grade().proof, undefined);
});

test("an unmet criterion still blocks after its findings are downgraded, and the repair prompt says which are not blocking", async () => {
  const gate = provingGate({ grades: [needsChanges([bug()], { criteria: unmet })], outcomes: [{ exit_code: 0, output: "1 passed\n" }] });
  const result = await gate.evaluate();
  assert.equal(result.action, "repair");
  assert.equal(result.grade?.status, "needs_changes");
  assert.equal(result.grade?.submitted_status, undefined);
  assert.equal(result.grade?.findings[0]?.severity, "warning");
  assert.match(result.repair_prompt ?? "", /- unmet: correct/);
  assert.match(result.repair_prompt ?? "", /src\/app\.py:3 \[warning\] subtracts instead of adds \(not blocking: its repro passed\)/);
});

test("one proven finding keeps the verdict blocking while another is downgraded", async () => {
  const other = bug({ line: 7, reason: "loses the sign", repro: repro({ argv: ["python", "-c", "import sys; sys.exit(0)"], file: undefined, expect: "sign" }) });
  const gate = provingGate({ grades: [needsChanges([bug(), other])], outcomes: [{}, { exit_code: 0, output: "" }] });
  const result = await gate.evaluate();
  assert.equal(result.action, "repair");
  assert.deepEqual(result.grade?.findings.map(finding => `${finding.line}:${finding.severity}:${finding.proof?.reason}`), ["3:error:repro_failed", "7:warning:repro_passed"]);
  assert.equal(gate.runs.length, 2);
  assert.equal(gate.runs[1]?.file, undefined);
});

test("repros run only within the run's time left", async () => {
  const short = provingGate({ grades: [needsChanges([bug()])], remainingMs: REPRO_RESERVE_MS + REPRO_OVERHEAD_MS + 5_000 });
  const result = await short.evaluate();
  assert.equal(short.runs.length, 0, "no repro starts that could not finish before the deadline");
  assert.equal(result.grade?.findings[0]?.proof?.reason, "time_budget");
  assert.equal(result.action, "pass");

  const clipped = provingGate({ grades: [needsChanges([bug()])], remainingMs: REPRO_RESERVE_MS + REPRO_OVERHEAD_MS + 75_000 });
  await clipped.evaluate();
  assert.equal(clipped.runs[0]?.timeoutMs, 75_000);

  const ample = provingGate({ grades: [needsChanges([bug()])], remainingMs: 60 * 60_000 });
  await ample.evaluate();
  assert.equal(ample.runs[0]?.timeoutMs, REPRO_TIMEOUT_MS);
});

test("a grader cannot supply its own proof or post-proof fields", async () => {
  const forged = needsChanges([bug({ repro: undefined, proof: { outcome: "proven", reason: "repro_failed", exit_code: 1 } })],
    { submitted_status: "passed", proof: { proven: 9, downgraded: 0, reasons: {}, repro_runs: 9, repro_ms: 0 } });
  const proving = await provingGate({ grades: [forged] }).evaluate();
  assert.deepEqual(proving.grade?.findings[0]?.proof, { outcome: "downgraded", reason: "no_repro" });
  assert.equal(proving.grade?.submitted_status, "needs_changes");
  assert.equal(proving.grade?.proof?.proven, 0);
  const legacy = await provingGate({ grades: [forged], prove: false }).evaluate();
  assert.equal(legacy.grade?.findings[0]?.proof, undefined);
  assert.equal(legacy.grade?.submitted_status, undefined);
  assert.equal(legacy.grade?.proof, undefined);
});

test("an aborted run stops proving instead of recording a downgrade", async () => {
  const controller = new AbortController();
  const gate = provingGate({ grades: [needsChanges([bug()])], controller, outcomes: [new Error("container killed")] });
  const push = gate.runs.push.bind(gate.runs);
  gate.runs.push = (...items: ReproRun[]) => { controller.abort(new Error("run_cancelled")); return push(...items); };
  await assert.rejects(gate.evaluate());
  assert.equal(gate.grade(), undefined, "no verdict is recorded from an interrupted proof");
});

test("unanimous sampling counts a sample whose findings were all unproven as a pass and keeps sampling", async () => {
  const gate = provingGate({ sampling: { samples: 3, aggregate: "unanimous" }, grades: [needsChanges([bug()]), passing, passing], outcomes: [{ exit_code: 0, output: "" }] });
  const result = await gate.evaluate();
  assert.equal(result.action, "pass");
  assert.equal(gate.graded(), 3);
  assert.deepEqual(result.grade?.sample_verdicts, [
    { status: "passed", grader_attempts: 1, submitted_status: "needs_changes", downgraded: 1 },
    { status: "passed", grader_attempts: 1 },
    { status: "passed", grader_attempts: 1 },
  ]);
});

test("unanimous sampling stops at the first sample with a proven finding", async () => {
  const gate = provingGate({ sampling: { samples: 3, aggregate: "unanimous" }, grades: [passing, needsChanges([bug()]), passing] });
  const result = await gate.evaluate();
  assert.equal(result.action, "repair");
  assert.equal(gate.graded(), 2);
  assert.deepEqual(result.grade?.sample_verdicts?.[1], { status: "needs_changes", grader_attempts: 1, proven: 1 });
});

test("identical repros across samples run once, and the counts cover every sample", async () => {
  const sample = needsChanges([bug()]);
  const gate = provingGate({ sampling: { samples: 3, aggregate: "unanimous" }, grades: [sample, sample, sample], outcomes: [{ exit_code: 0, output: "" }] });
  const result = await gate.evaluate();
  assert.equal(result.action, "pass");
  assert.equal(gate.runs.length, 1);
  assert.deepEqual({ ...gate.grade().proof, repro_ms: 0 }, { proven: 0, downgraded: 3, reasons: { repro_passed: 3 }, repro_runs: 1, repro_ms: 0 });
});

test("under majority sampling a proven finding decides the verdict, and an unproven one is a pass vote", async () => {
  const proven = provingGate({ sampling: { samples: 3, aggregate: "majority" }, grades: [needsChanges([bug()]), passing, passing] });
  const blocked = await proven.evaluate();
  assert.equal(blocked.action, "repair");
  assert.equal(proven.graded(), 1, "a failure the harness reproduced is not outvoted");
  assert.equal(blocked.grade?.findings[0]?.proof?.outcome, "proven");

  const unproven = provingGate({ sampling: { samples: 3, aggregate: "majority" }, grades: [needsChanges([bug({ repro: repro({ expect: "never printed" }) })]), passing, passing] });
  const passed = await unproven.evaluate();
  assert.equal(passed.action, "pass");
  assert.equal(unproven.graded(), 2);

  // Two samples that only disagree on criteria still vote as before.
  const criteria = provingGate({ sampling: { samples: 3, aggregate: "majority" }, grades: [needsChanges([], { criteria: unmet }), passing, passing] });
  assert.equal((await criteria.evaluate()).action, "pass");
  assert.equal(criteria.graded(), 3);
});

test("under parallel sampling the sample with a proven finding is the deciding one", async () => {
  const gate = provingGate({ sampling: { samples: 3, aggregate: "majority", parallel: true }, grades: [passing, needsChanges([bug()]), passing] });
  const result = await gate.evaluate();
  assert.equal(result.action, "repair");
  assert.equal(result.grade?.findings[0]?.proof?.outcome, "proven");
});

test("a fatal error in a parallel batch stops the repro a sibling sample started", { timeout: 5_000 }, async () => {
  let reproSignal: AbortSignal | undefined; let graded = 0;
  const gate = new QualityGate({
    profile: { id: "p", rubric: RUBRIC, maxRepairs: 2, grader: { samples: 3, aggregate: "majority", parallel: true } },
    snapshot: async () => ({ hash: HASH, path: "/snapshot" }),
    verify: async () => ({ status: "passed", checks: [] }),
    grade: async () => {
      if (++graded === 1) return needsChanges([bug()]);
      await new Promise(resolve => setTimeout(resolve, 10));
      throw new Error("workflow_budget_exhausted");
    },
    runRepro: async (_candidate, _run, input) => {
      reproSignal = input.signal;
      return await new Promise<never>((_resolve, reject) => input.signal.addEventListener("abort", () => reject(input.signal.reason), { once: true }));
    },
  });
  await assert.rejects(gate.evaluate({ run_id: "r", worktree: "/w", baseline: "a".repeat(40), requirement: "fix add", attempt: 1, signal: new AbortController().signal }), /workflow_budget_exhausted/);
  assert.equal(reproSignal?.aborted, true);
});

const valid = (findings: unknown[]) => validateGrade(needsChanges(findings), HASH, RUBRIC);
const rejectedRepro = (value: unknown) => assert.throws(() => valid([bug({ repro: value })]), /^Error: Invalid grader repro/, JSON.stringify(value)?.slice(0, 200));

test("validateGrade accepts a well-formed repro, with or without a file and cwd", () => {
  assert.deepEqual(valid([bug()]).findings[0]?.repro, repro());
  assert.ok(valid([bug({ repro: { argv: ["node", "-e", "process.exit(1)"], expect: "boom" } })]));
  assert.ok(valid([bug({ repro: repro({ cwd: "agent-runtime" }) })]));
  assert.ok(valid(Array.from({ length: MAX_REPROS }, () => bug())));
  assert.ok(valid([bug({ repro: repro({ file: { path: "tests/new.py", content: "x".repeat(MAX_REPRO_FILE_BYTES) } }) })]));
});

test("validateGrade rejects a malformed repro", () => {
  for (const value of [null, "pytest", [], {}, { ...repro(), argv: [] }, { ...repro(), argv: "pytest" }, { ...repro(), argv: [""] }, { ...repro(), argv: ["a\0b"] },
    { ...repro(), argv: Array.from({ length: 33 }, () => "x") }, { ...repro(), argv: ["x".repeat(4097)] }, { ...repro(), argv: [7] },
    { ...repro(), cwd: "/abs" }, { ...repro(), cwd: "../up" }, { ...repro(), cwd: 3 },
    { ...repro(), file: { path: "/etc/passwd", content: "x" } }, { ...repro(), file: { path: "tests/../../x.py", content: "x" } },
    { ...repro(), file: { path: ".", content: "x" } }, { ...repro(), file: { path: ".git/hooks/pre-commit", content: "x" } },
    { ...repro(), file: { path: "agent-runtime/node_modules/x.js", content: "x" } }, { ...repro(), file: { path: "tests/a\nb.py", content: "x" } },
    { ...repro(), file: { path: "tests/x.py", content: "x".repeat(MAX_REPRO_FILE_BYTES + 1) } }, { ...repro(), file: { path: "tests/x.py", content: "a\0b" } },
    { ...repro(), file: { path: "tests/x.py" } }, { ...repro(), file: "tests/x.py" },
    { ...repro(), expect: undefined }, { ...repro(), expect: "" }, { ...repro(), expect: "   " }, { ...repro(), expect: "two\nlines" }, { ...repro(), expect: "e".repeat(201) },
    { ...repro(), timeoutMs: 1 }]) rejectedRepro(value);
  assert.throws(() => valid(Array.from({ length: MAX_REPROS + 1 }, () => bug())), /^Error: Invalid grader repro/);
});

async function withSnapshot(run: (root: string) => Promise<void>) {
  const root = await mkdtemp(path.join(os.tmpdir(), "finding-proof-"));
  try {
    await mkdir(path.join(root, "src")); await mkdir(path.join(root, "tests"));
    await writeFile(path.join(root, "src", "app.py"), "def add(a, b):\n    return a + b\n\n\n\n\n\n");
    await writeFile(path.join(root, "tests", "test_app.py"), "def test_app():\n    pass\n");
    await run(root);
  } finally { await rm(root, { recursive: true, force: true }); }
}

test("a repro file must be new to the candidate snapshot", () => withSnapshot(async root => {
  const grade = (file: Repro["file"]) => validateGrade(needsChanges([bug({ repro: repro({ file }) })]), HASH, RUBRIC);
  await verifyGradeEvidence(grade({ path: "tests/test_repro_add.py", content: REPRO_TEST }), root);
  await assert.rejects(verifyGradeEvidence(grade({ path: "tests/test_app.py", content: REPRO_TEST }), root), /repro file tests\/test_app\.py already exists/);
  await assert.rejects(verifyGradeEvidence(grade({ path: "src", content: REPRO_TEST }), root), /repro file src already exists/);
}));

test("the grader's submit_grade takes a repro and rejects one that would overwrite a candidate file", () => withSnapshot(async root => {
  const tools = new Map<string, any>();
  const previous = { w: process.env.PI_AGENT_WORKTREE, g: process.env.PI_AGENT_GRADER_JSON };
  process.env.PI_AGENT_WORKTREE = root;
  process.env.PI_AGENT_GRADER_JSON = JSON.stringify({ candidate_hash: HASH, rubric: RUBRIC });
  try {
    const extension = await import(pathToFileURL(path.resolve(import.meta.dirname, "../../extensions/grader.ts")).href);
    extension.default({ on: () => undefined, registerTool: (tool: any) => tools.set(tool.name, tool) });
  } finally {
    if (previous.w === undefined) delete process.env.PI_AGENT_WORKTREE; else process.env.PI_AGENT_WORKTREE = previous.w;
    if (previous.g === undefined) delete process.env.PI_AGENT_GRADER_JSON; else process.env.PI_AGENT_GRADER_JSON = previous.g;
  }
  const submit = tools.get("submit_grade");
  const findingSchema = submit.parameters.properties.findings.items;
  assert.deepEqual(Object.keys(findingSchema.properties.repro.properties).sort(), ["argv", "cwd", "expect", "file"]);
  assert.ok(!findingSchema.required.includes("repro"), "a warning needs no repro");
  await assert.rejects(submit.execute("t1", needsChanges([bug({ repro: repro({ file: { path: "tests/test_app.py", content: REPRO_TEST } }) })])), /already exists/);
  const result = await submit.execute("t2", needsChanges([bug()]));
  assert.equal(result.details.findings[0].repro.expect, "add(2, 2) should be 4");
}));

test("writeNewFiles writes a repro into the scratch workspace and never over an existing file or through a symlink", async () => {
  const root = await realpath(await mkdtemp(path.join(os.tmpdir(), "scratch-files-")));
  const outside = await realpath(await mkdtemp(path.join(os.tmpdir(), "scratch-outside-")));
  try {
    await mkdir(path.join(root, "tests")); await writeFile(path.join(root, "tests", "test_app.py"), "keep\n");
    writeNewFiles(root, [{ path: "tests/deep/test_repro.py", content: REPRO_TEST }]);
    assert.equal(await readFile(path.join(root, "tests/deep/test_repro.py"), "utf8"), REPRO_TEST);
    assert.throws(() => writeNewFiles(root, [{ path: "tests/test_app.py", content: "clobber" }]), /EEXIST|exists/);
    assert.equal(await readFile(path.join(root, "tests/test_app.py"), "utf8"), "keep\n");
    assert.throws(() => writeNewFiles(root, [{ path: "../escape.py", content: "x" }]), /Invalid scratch file/);
    await symlink(outside, path.join(root, "linked"));
    assert.throws(() => writeNewFiles(root, [{ path: "linked/escape.py", content: "x" }]), /Invalid scratch file/);
    await assert.rejects(readFile(path.join(outside, "escape.py")));
  } finally { await rm(root, { recursive: true, force: true }); await rm(outside, { recursive: true, force: true }); }
});

test("DockerVerifier runs a repro in the trusted layout with its file passed to the scratch workspace, and returns its whole log", async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), "repro-verifier-"));
  try {
    await mkdir(path.join(root, "candidate"));
    let spec: RunnerSpec | undefined; let containerTimeout = 0;
    const run: RunContainer = async ({ args, timeoutMs }) => {
      spec = JSON.parse(args.at(-1)!) as RunnerSpec; containerTimeout = timeoutMs;
      const out = args[args.findIndex(arg => arg.endsWith(",dst=/out"))]!.split(",")[1]!.slice(4);
      await writeFile(path.join(out, `${spec.checks[0]!.file}.log`), `${"noise\n".repeat(3000)}${FAILED}`);
      return { output: "", stdout: `${JSON.stringify({ pi_verify: 1, seq: 1, name: spec.checks[0]!.name, exit: 1, timed_out: false, duration_ms: 900, log_truncated: false })}\n`, exit: 0, timedOut: false };
    };
    const profile = validateProfile({ id: "p", repository: "o/r", image: `sha256:${"0".repeat(64)}`, rubric: ["ok"], allowedPaths: ["src"], baselinePaths: ["tests"], checks: [{ name: "t", argv: ["true"], cwd: ".", timeoutMs: 1000 }], isolation: "per_check" });
    const verifier = new DockerVerifier(profile, { runContainer: run, removeContainer: async () => undefined, scheduler: new VerifierScheduler(1) });
    const outcome = await verifier.repro({ hash: HASH, path: path.join(root, "candidate") }, { id: "abc123", argv: ["python", "-m", "pytest", "-q", "tests/test_repro_add.py"], cwd: ".", file: repro().file, timeoutMs: 30_000 }, new AbortController().signal);
    assert.equal(spec?.runner, "mode", "a repro always uses the per-mode runner, whatever the profile's isolation");
    assert.equal(spec?.mode, "baseline", "candidate code with the baseline's trusted test and config paths");
    assert.deepEqual(spec?.baselinePaths, ["tests"]);
    assert.deepEqual(spec?.files, [repro().file]);
    assert.deepEqual(spec?.checks.map(check => [check.argv, check.cwd, check.timeoutMs]), [[["python", "-m", "pytest", "-q", "tests/test_repro_add.py"], ".", 30_000]]);
    assert.equal(containerTimeout, 30_000 + REPRO_OVERHEAD_MS);
    assert.equal(outcome.exit_code, 1);
    assert.equal(outcome.timed_out, false);
    assert.ok(outcome.output.endsWith(FAILED), "the whole log, not an excerpt, so the expected text is found anywhere in it");
  } finally { await rm(root, { recursive: true, force: true }); }
});
