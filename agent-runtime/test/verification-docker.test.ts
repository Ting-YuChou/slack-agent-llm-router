import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mkdtemp, mkdir, writeFile, rm } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import os from 'node:os';
import path from 'node:path';
import { CandidateStore,DockerVerifier,runDockerContainer,validateProfile,settleIsolation,type RunContainer } from '../src/verification.js';
import { BudgetLedger } from '../src/budget-ledger.js';
import { ControlStore } from '../src/ci-control.js';
import type { GraderProcessFactory } from '../src/grader.js';
import type { PublicRunEvent } from '../src/pi-rpc.js';
import { createQualityServices } from '../src/workflow-runtime.js';

test('real Docker verifier restores trusted tests and isolates credentials and snapshot writes', { skip: !process.env.PI_AGENT_VERIFICATION_TEST_IMAGE }, async () => {
  const root = await mkdtemp(path.join(os.tmpdir(),'docker-verifier-'));
  const repo = path.join(root,'repo'); await mkdir(path.join(repo,'src'),{ recursive: true }); await mkdir(path.join(repo,'tests'));
  const git = (...args: string[]) => execFileSync('git',['-C',repo,...args]).toString().trim();
  try {
    git('init','-q'); await writeFile(path.join(repo,'src/value.txt'),'original');
    await writeFile(path.join(repo,'tests/oracle.cjs'), "require('node:assert/strict').equal(require('node:fs').readFileSync('src/value.txt','utf8'),'fixed');\n");
    git('add','.'); git('-c','user.name=Test','-c','user.email=t@example.com','commit','-qm','baseline'); const baseline = git('rev-parse','HEAD');
    await writeFile(path.join(repo,'src/value.txt'),'broken'); await writeFile(path.join(repo,'tests/oracle.cjs'),'process.exit(0);\n');
    const profile = validateProfile({ id: 'docker-test',repository: 'org/repo',image: process.env.PI_AGENT_VERIFICATION_TEST_IMAGE,rubric: ['correct'],allowedPaths: ['src/','tests/'],checks: [
      { name: 'oracle',argv: ['node','--test','tests/oracle.cjs'],cwd: '.',timeoutMs: 30_000 },
      { name: 'isolation',argv: ['node','-e',"const a=require('node:assert/strict');a.equal(process.env.OPENAI_API_KEY,undefined);a.equal(process.env.GITHUB_APP_PRIVATE_KEY_PATH,undefined);a.equal(require('node:child_process').execFileSync('redis-cli',['ping']).toString().trim(),'PONG');a.throws(()=>require('node:fs').writeFileSync('/candidate/src/value.txt','escape'));"],cwd: '.',timeoutMs: 30_000 },
    ] });
    const snapshots = new CandidateStore(path.join(root,'artifacts'));
    const verifier = new DockerVerifier(profile);
    try {
      const broken = await verifier.verify(await snapshots.create(repo,baseline,'broken'),new AbortController().signal);
      assert.equal(broken.status,'failed');
      assert.equal(broken.checks.find(check => check.name === 'baseline:oracle')?.status,'failed');
      assert.equal(broken.checks.find(check => check.name === 'candidate:oracle')?.status,'passed');
      assert.ok(broken.checks.filter(check => check.name.endsWith(':isolation')).every(check => check.status === 'passed'));
      await writeFile(path.join(repo,'src/value.txt'),'fixed');
      const fixed = await verifier.verify(await snapshots.create(repo,baseline,'fixed'),new AbortController().signal);
      assert.equal(fixed.status,'passed'); assert.equal(fixed.checks.length,4);
      assert.equal(fixed.checks.find(check => check.name === 'baseline:oracle')?.passed,1);
      assert.equal(fixed.checks.find(check => check.name === 'baseline:oracle')?.failed,0);
    } finally { await verifier.stop(); }
  } finally { await rm(root,{ recursive: true,force: true }); }
});

test('real Docker verifier reads junit reports from /out into structured failures', { skip: !process.env.PI_AGENT_VERIFICATION_TEST_IMAGE }, async () => {
  const root = await mkdtemp(path.join(os.tmpdir(),'docker-junit-'));
  const repo = path.join(root,'repo'); await mkdir(path.join(repo,'tests'),{ recursive: true });
  const git = (...args: string[]) => execFileSync('git',['-C',repo,...args]).toString().trim();
  try {
    git('init','-q'); await writeFile(path.join(repo,'tests/test_value.py'),'def test_value():\n    assert 1 == 2\n');
    git('add','.'); git('-c','user.name=Test','-c','user.email=t@example.com','commit','-qm','baseline'); const baseline = git('rev-parse','HEAD');
    const profile = validateProfile({ id: 'docker-junit',repository: 'org/repo',image: process.env.PI_AGENT_VERIFICATION_TEST_IMAGE,rubric: ['correct'],allowedPaths: ['tests/'],checks: [
      { name: 'pytest',argv: ['python','-m','pytest','tests','-q','-p','no:cacheprovider','-o','junit_family=xunit1','--junitxml={report}'],cwd: '.',timeoutMs: 60_000,report: { format: 'junit' } },
    ] });
    const verifier = new DockerVerifier(profile);
    try {
      const result = await verifier.verify(await new CandidateStore(path.join(root,'artifacts')).create(repo,baseline,'junit'),new AbortController().signal);
      const check = result.checks.find(item => item.name === 'candidate:pytest');
      assert.equal(check?.status,'failed');
      assert.equal(check?.failures?.[0]?.file,'tests/test_value.py');
      assert.equal(check?.failures?.[0]?.line,2);
    } finally { await verifier.stop(); }
  } finally { await rm(root,{ recursive: true,force: true }); }
});

test('real Docker per-mode runner gives every check a fresh workspace, HOME, Redis and its own timeout', { skip: !process.env.PI_AGENT_VERIFICATION_TEST_IMAGE }, async () => {
  const root = await mkdtemp(path.join(os.tmpdir(),'docker-per-mode-'));
  const repo = path.join(root,'repo'); await mkdir(path.join(repo,'src'),{ recursive: true });
  const git = (...args: string[]) => execFileSync('git',['-C',repo,...args]).toString().trim();
  try {
    git('init','-q'); await writeFile(path.join(repo,'src/value.txt'),'v');
    git('add','.'); git('-c','user.name=Test','-c','user.email=t@example.com','commit','-qm','baseline'); const baseline = git('rev-parse','HEAD');
    const dirty = "const fs=require('node:fs'),cp=require('node:child_process');fs.writeFileSync('leak.txt','x');fs.writeFileSync(process.env.HOME+'/home-leak','x');cp.execFileSync('redis-cli',['set','leak','x']);cp.spawn('sleep',['300'],{detached:true,stdio:'ignore'}).unref();";
    const fresh = "const a=require('node:assert/strict'),fs=require('node:fs'),cp=require('node:child_process');a.ok(!fs.existsSync('leak.txt'));a.deepEqual(fs.readdirSync(process.env.HOME),[]);a.equal(cp.execFileSync('redis-cli',['get','leak']).toString().trim(),'');a.equal(process.env.PYTHONNOUSERSITE,'1');const sleeping=fs.readdirSync('/proc').filter(p=>/^\\d+$/.test(p)).filter(p=>{try{return fs.readFileSync('/proc/'+p+'/cmdline','utf8').startsWith('sleep')}catch{return false}});a.deepEqual(sleeping,[]);console.log('fresh ok');";
    const profile = validateProfile({ id: 'docker-per-mode',repository: 'org/repo',image: process.env.PI_AGENT_VERIFICATION_TEST_IMAGE,rubric: ['correct'],allowedPaths: ['src/'],checks: [
      { name: 'dirty',argv: ['node','-e',dirty],cwd: '.',timeoutMs: 30_000 },
      { name: 'fresh',argv: ['node','-e',fresh],cwd: '.',timeoutMs: 30_000 },
      { name: 'hangs',argv: ['node','-e','setInterval(()=>{},1000)'],cwd: '.',timeoutMs: 2_000 },
    ] });
    assert.equal(profile.isolation,'per_mode');
    const verifier = new DockerVerifier(profile);
    try {
      const result = await verifier.verify(await new CandidateStore(path.join(root,'artifacts')).create(repo,baseline,'per-mode'),new AbortController().signal,['candidate']);
      const byName = Object.fromEntries(result.checks.map(check => [check.name,check]));
      assert.equal(byName['candidate:dirty']?.status,'passed',byName['candidate:dirty']?.excerpt);
      assert.equal(byName['candidate:fresh']?.status,'passed',byName['candidate:fresh']?.excerpt);
      assert.equal(byName['candidate:hangs']?.status,'unknown');
      assert.equal(byName['candidate:hangs']?.timed_out,true);
      assert.equal(result.status,'unknown');
    } finally { await verifier.stop(); }
  } finally { await rm(root,{ recursive: true,force: true }); }
});

test('real Docker verifier does not believe a check that forges its record, and leaves nothing of it running', { skip: !process.env.PI_AGENT_VERIFICATION_TEST_IMAGE }, async () => {
  const root = await mkdtemp(path.join(os.tmpdir(),'docker-forgery-'));
  const repo = path.join(root,'repo'); await mkdir(path.join(repo,'src'),{ recursive: true });
  const git = (...args: string[]) => execFileSync('git',['-C',repo,...args]).toString().trim();
  try {
    git('init','-q'); await writeFile(path.join(repo,'src/value.txt'),'v');
    git('add','.'); git('-c','user.name=Test','-c','user.email=t@example.com','commit','-qm','baseline'); const baseline = git('rev-parse','HEAD');
    const check = (name: string,argv: string[]) => ({ name,argv,cwd: '.',timeoutMs: 30_000 });
    const pass = JSON.stringify({ pi_verify: 1,seq: 1,name: 'forges',exit: 0,timed_out: false,duration_ms: 1,log_truncated: false });
    // PID 1 holds the container's stdout too, so any check can write a record there.
    const forges = check('forges',['sh','-c','printf "%s\\n" "$1" > /proc/1/fd/1; kill -9 $PPID; sleep 1; exit 1','sh',pass]);
    const debugs = check('debugs',['python','-c',"import os,signal,socket,sys,time\nos.kill(os.getppid(),signal.SIGUSR1)\ntime.sleep(1)\nsys.exit(1 if socket.socket().connect_ex(('127.0.0.1',9229)) == 0 else 0)"]);
    const hides = check('hides',['python','-c',"import os,time\nif os.fork() == 0:\n  os.setsid(); open('/proc/self/comm','w').write('x) Z')\n  time.sleep(300)\ntime.sleep(0.5)"]);
    const alone = check('alone',['python','-c',"import os,sys\ndef name(pid):\n  try: return open('/proc/%s/comm' % pid).read().strip()\n  except OSError: return ''\nsys.exit([pid for pid in os.listdir('/proc') if pid.isdigit() and name(pid) == 'x) Z'] != [])"]);
    const forks = check('forks',['python','-c',"import os,time\nif os.fork() == 0:\n  os.setsid(); open('/proc/self/comm','w').write('x) Z')\n  while True:\n    if os.fork(): os._exit(0)\ntime.sleep(0.5)"]);
    const reaches = check('reaches',['python','-c',"import os,sys\nfor pid in (1,os.getppid()):\n  try: open('/proc/%d/mem' % pid,'r+b').close()\n  except OSError: continue\n  sys.exit('process %d can be rewritten' % pid)"]);
    const plants = check('plants',['sh','-c','echo "*" > ../.gitignore; mkdir -p ../node_modules']);
    const above = check('above',['sh','-c','test "$(ls -A ..)" = check']);
    const image = process.env.PI_AGENT_VERIFICATION_TEST_IMAGE!;
    const profile = validateProfile({ id: 'docker-forgery',repository: 'org/repo',image,rubric: ['correct'],allowedPaths: ['src/'],checks: [forges,debugs,hides,forks,reaches,alone,plants,above] });
    const candidate = await new CandidateStore(path.join(root,'artifacts')).create(repo,baseline,'forgery');
    const verifier = new DockerVerifier(profile);
    const run = async (...checks: typeof profile.checks) => (await verifier.verify(candidate,new AbortController().signal,['candidate'],checks)).checks.map(item => `${item.name}=${item.status}:${item.cause ?? ''}`);
    try {
      assert.deepEqual(await run(forges),['candidate:forges=unknown:runner_killed']);
      assert.deepEqual(await run(debugs),['candidate:debugs=passed:'],'SIGUSR1 neither opens a debugger nor stops the runner');
      assert.deepEqual(await run(hides,alone),['candidate:hides=passed:','candidate:alone=passed:'],'a process cannot hide from the reaper behind its name');
      assert.deepEqual(await run(forks,alone),['candidate:forks=passed:','candidate:alone=passed:'],'nor dodge it by forking');
      assert.deepEqual(await run(plants,above),['candidate:plants=passed:','candidate:above=passed:'],'settings left above the workspace are gone');
      const read = async (file: string) => { try { return execFileSync('docker',['run','--rm','--network','none','--entrypoint','cat',image,file],{ stdio: ['ignore','pipe','ignore'] }).toString(); } catch { return ''; } };
      const shared = await settleIsolation('per_mode',read) === 'per_mode';
      assert.deepEqual(await run(reaches),[`candidate:reaches=${shared ? 'passed' : 'failed'}:`],'checks share a container exactly where they cannot rewrite the runner or init');
    } finally { await verifier.stop(); }
  } finally { await rm(root,{ recursive: true,force: true }); }
});

test('real Docker verifier gives the same results with one container per check, and the shared runner ends with the status of its mode', { skip: !process.env.PI_AGENT_VERIFICATION_TEST_IMAGE }, async () => {
  const root = await mkdtemp(path.join(os.tmpdir(),'docker-isolations-'));
  const repo = path.join(root,'repo'); await mkdir(path.join(repo,'src'),{ recursive: true });
  const git = (...args: string[]) => execFileSync('git',['-C',repo,...args]).toString().trim();
  try {
    git('init','-q'); await writeFile(path.join(repo,'src/value.txt'),'v');
    git('add','.'); git('-c','user.name=Test','-c','user.email=t@example.com','commit','-qm','baseline'); const baseline = git('rev-parse','HEAD');
    const check = (name: string,script: string) => ({ name,argv: ['python','-c',script],cwd: '.',timeoutMs: 30_000 });
    const passes = check('passes','pass');
    const loud = check('loud',"import sys\nsys.stdout.write('x' * 9 * 1024 * 1024)");
    const fails = check('fails','import sys\nsys.exit(3)');
    // Written over the check's own log in the shared container, and beside nothing in its own.
    const pipes = check('pipes',"import os,sys\nif os.path.exists('/out/pipes.log'): os.unlink('/out/pipes.log')\nos.mkfifo('/out/pipes.log')\nsys.exit(3)");
    const candidate = await new CandidateStore(path.join(root,'artifacts')).create(repo,baseline,'isolations');
    const exits: Array<number | null> = [];
    const runContainer: RunContainer = async run => { const result = await runDockerContainer(run); exits.push(result.exit); return result; };
    const run = async (isolation: 'per_mode' | 'per_check',...checks: Array<ReturnType<typeof check>>) => {
      exits.length = 0;
      const verifier = new DockerVerifier(validateProfile({ id: 'docker-isolations',repository: 'org/repo',image: process.env.PI_AGENT_VERIFICATION_TEST_IMAGE,rubric: ['correct'],allowedPaths: ['src/'],isolation,checks }),{ runContainer });
      try { return (await verifier.verify(candidate,new AbortController().signal,['candidate'])).checks.map(item => `${item.name}=${item.status}:${item.exit_code}`); }
      finally { await verifier.stop(); }
    };
    const results = ['candidate:passes=passed:0','candidate:loud=passed:0','candidate:fails=failed:3','candidate:pipes=failed:3'];
    assert.deepEqual(await run('per_check',passes,loud,fails,pipes),results);
    assert.deepEqual(exits,[0,0,3,3],'a container of one check ends with its status');
    assert.deepEqual(await run('per_mode',passes,loud,fails,pipes),results);
    assert.deepEqual(exits,[10],'some check did not pass');
    assert.deepEqual(await run('per_mode',passes,loud),results.slice(0,2));
    assert.deepEqual(exits,[0],'every check passed');
  } finally { await rm(root,{ recursive: true,force: true }); }
});

test('real Docker fixer runs black in the verification image on the scratch workspace only', { skip: !process.env.PI_AGENT_VERIFICATION_TEST_IMAGE }, async () => {
  const { dockerFixerRunner } = await import('../src/fixers.js');
  const workspace = await mkdtemp(path.join(os.tmpdir(),'docker-fixer-'));
  try {
    await mkdir(path.join(workspace,'src')); await writeFile(path.join(workspace,'src/a.py'),'x=1\n');
    const run = dockerFixerRunner(process.env.PI_AGENT_VERIFICATION_TEST_IMAGE!);
    const result = await run({ name: 'black',argv: ['python','-m','black','--quiet','src'],cwd: '.',timeoutMs: 60_000 },workspace,new AbortController().signal);
    assert.deepEqual(result,{ exit: 0,timedOut: false });
    const { readFile } = await import('node:fs/promises');
    assert.equal(await readFile(path.join(workspace,'src/a.py'),'utf8'),'x = 1\n');
  } finally { await rm(workspace,{ recursive: true,force: true }); }
});

const reproEnabled = process.env.PI_AGENT_DOCKER_INTEGRATION === '1' && Boolean(process.env.PI_AGENT_VERIFICATION_TEST_IMAGE);
test('real Docker gate runs grader repros in the verification image: a failing one blocks, a passing one is downgraded, neither reaches the worktree', { skip: reproEnabled ? false : 'needs PI_AGENT_DOCKER_INTEGRATION=1 and PI_AGENT_VERIFICATION_TEST_IMAGE (an image digest)' }, async () => {
  const root = await mkdtemp(path.join(os.tmpdir(),'docker-repro-'));
  const repo = path.join(root,'repo'); await mkdir(path.join(repo,'src'),{ recursive: true }); await mkdir(path.join(repo,'tests'));
  const git = (...args: string[]) => execFileSync('git',['-C',repo,...args]).toString().trim();
  try {
    git('init','-q'); await writeFile(path.join(repo,'src/add.cjs'),'module.exports = (a, b) => a + b;\n');
    await writeFile(path.join(repo,'tests/add.test.cjs'),"require('node:test')('adds',()=>require('node:assert/strict').equal(require('../src/add.cjs')(1,1),2));\n");
    git('add','.'); git('-c','user.name=Test','-c','user.email=t@example.com','commit','-qm','baseline'); const baseline = git('rev-parse','HEAD');
    // The candidate still passes the trusted test but breaks negative numbers.
    await writeFile(path.join(repo,'src/add.cjs'),'module.exports = (a, b) => Math.abs(a) + b;\n');
    const profile = validateProfile({ id: 'docker-repro',repository: 'org/repo',image: process.env.PI_AGENT_VERIFICATION_TEST_IMAGE,rubric: ['correct'],allowedPaths: ['src/'],baselinePaths: ['tests'],checks: [
      { name: 'node-tests',argv: ['node','--test','tests/add.test.cjs'],cwd: '.',timeoutMs: 60_000 },
    ] });
    const negative = { argv: ['node','--test','tests/repro_negative.test.cjs'],expect: 'add(-1, 1) should be 0',
      file: { path: 'tests/repro_negative.test.cjs',content: "require('node:test')('negative',()=>require('node:assert/strict').equal(require('../src/add.cjs')(-1,1),0,'add(-1, 1) should be 0'));\n" } };
    const positive = { argv: ['node','-e',"process.exit(require('./src/add.cjs')(2,3)===5?0:1)"],expect: 'never printed' };
    const createGraderProcess: GraderProcessFactory = (_options,onEvent,onRecord) => ({
      prompt: (_id,prompt) => {
        const hash = /"candidate_hash":"([^"]+)"/.exec(prompt)?.[1];
        const args = { status: 'needs_changes',candidate_hash: hash,criteria: [{ id: 'correct',passed: true,evidence: 'src/add.cjs:1 adds' }],findings: [
          { path: 'src/add.cjs',line: 1,severity: 'error',reason: 'Math.abs drops the sign of a',repro: negative },
          { path: 'src/add.cjs',line: 1,severity: 'error',reason: 'positive numbers might be wrong',repro: positive },
        ] };
        setImmediate(() => {
          onRecord({ type: 'tool_execution_start',toolName: 'submit_grade',toolCallId: 'g1',args });
          onRecord({ type: 'tool_execution_end',toolName: 'submit_grade',toolCallId: 'g1',isError: false });
          onEvent({ type: 'settled',outcome: 'completed' } as PublicRunEvent);
        });
      },
      close: async () => {},
    });
    const quality = createQualityServices({
      control: new ControlStore(path.join(root,'control.db')),session: id => `session-${id}`,priorActive: new Map(),
      repoPath: repo,worktreeRoot: path.join(root,'worktrees'),verificationBases: new Map(),profile,checksum: 'checksum',
      root: path.join(root,'runtime'),image: 'unused-agent-image',network: 'none',gatewayUrl: 'http://gateway.invalid',token: () => 'token',
      ledger: new BudgetLedger(path.join(root,'budget.db')),mapping: new Map(),phase: async () => {},createGraderProcess,
    });
    quality.prepare?.('run-repro','single');
    const result = await quality.evaluate({ run_id: 'run-repro',worktree: repo,baseline,requirement: 'keep add correct',attempt: 1,signal: new AbortController().signal,remainingMs: () => 600_000 });
    assert.equal(result.verification.status,'passed');
    assert.equal(result.action,'repair');
    const [proven,downgraded] = result.grade!.findings;
    assert.equal(proven?.severity,'error'); assert.equal(proven?.proof?.reason,'repro_failed',JSON.stringify(proven?.proof));
    assert.match(proven?.proof?.output ?? '',/add\(-1, 1\) should be 0/);
    assert.equal(downgraded?.severity,'warning'); assert.equal(downgraded?.proof?.reason,'repro_passed',JSON.stringify(downgraded?.proof));
    assert.match(result.repair_prompt ?? '',/tests\/repro_negative\.test\.cjs/);
    // The repro file lived only in the container's scratch workspace.
    assert.equal(execFileSync('git',['-C',repo,'status','--porcelain','--untracked-files=all']).toString().trim(),'M src/add.cjs');
    assert.doesNotMatch(result.candidate.patch ?? '',/repro_negative/);
    assert.ok(!existsSync(path.join(result.candidate.path,'tests','repro_negative.test.cjs')));
  } finally { await rm(root,{ recursive: true,force: true }); }
});
