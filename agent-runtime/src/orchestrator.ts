import { createHash, randomUUID } from "node:crypto";
import { taskMode, type TaskMode } from "./task-mode.js";

import { listAgentModels, resolveAgentModel } from "./agent-model.js";
import type { RouteDecision } from "./jev-router.js";
import type { AgentLimits } from "./agent-limits.js";
import type { ApprovalLedger } from "./approval-ledger.js";
import { ApprovalStore, type PersistedApproval } from "./policy.js";
import type { PublicRunEvent, RunOutcome, UiResponse } from "./pi-rpc.js";
import { interruptRestartedRun, type RuntimeStateStore } from "./runtime-state.js";
import { appendRunEvent, eventsAfter } from "./run-events.js";
import { workflowMode, type InvestigationDegraded, type WorkflowMode, type WorkflowNode } from "./structured-workflow.js";
import { WorkflowBudget } from "./workflow-budget.js";
import { NO_CHANGES_STATUS, type Candidate, type GateInput, type GateResult, type GateTiming } from "./quality-gate.js";
import { classifyGateError, failureCause, HarnessError, type RunFailure } from "./error-taxonomy.js";
import { promptTelemetry, renderPrompt } from "./prompts.js";
import type { FixResult } from "./fixers.js";
import { computeHarnessMetrics, type HarnessMetrics } from "./harness-metrics.js";
import { summarizePolicy, type PolicyDecision, type PolicySummary } from "./policy-decision.js";
import { redact } from "./telemetry.js";
import { DEFAULT_DIFF_LIMITS, DiffLimitError } from "./worktree-manager.js";
import type { TraceSignal } from "./tracing.js";
import { PatchApplyError } from "./patch-archive.js";
import { MIN_CHECKS_WINDOW_MS, rejected, type WriterChecksRequest, type WriterChecksResponse } from "./writer-checks.js";
import { SHORT_TIME_SHARE } from "./budget-notice.js";
import type { DiskQuota } from "./disk-usage.js";
import type { AttemptStartup } from "./startup-timing.js";

export interface QualityServices {
  evaluate(input: GateInput): Promise<GateResult>;
  assertUnchanged(candidate: Candidate, input: GateInput): Promise<void>;
  execution(id: string, parent: string, role: "implementation" | "discussion", attempt: number, phase: "start" | "end", queueMs?: number): void | Promise<void>;
  stop?(id: string): Promise<void>;
  open?(id: string, initialCost: number): void;
  close?(id: string): void;
  archive?(input: GateInput): Promise<void>;
  elapsedMs?(id: string): number;
  activeTimeoutMs?: number;
  maxCostUsd?: number;
  structured?: { enabled: boolean; maxCostUsd: number; activeTimeoutMs: number };
  prepare?(id: string, mode: WorkflowMode): void;
  /** Read-only discovery; resolves to the writer's implementation brief. `degraded` hears each investigation that continued unresolved. */
  discover?(input: GateInput & { owner: string; initial_active_ms: number; degraded?(event: InvestigationDegraded): void }): Promise<string>;
  writerStarted?(id: string): void;
  canResume?(id: string): boolean;
  resumeElapsed?(id: string): number;
  resumeCheckpoint?(id: string): number;
  stopDiscovery?(id: string): Promise<void>;
  validateResume?(input: GateInput): Promise<void>;
  tasks?(id: string): WorkflowNode[];
  /** The writer's own candidate-only check runs (run_checks). */
  runChecks?(request: WriterChecksRequest): Promise<WriterChecksResponse>;
  /** Repairs the profile allows; a diff over the limits on an attempt within it is repaired, not failed. */
  maxRepairs?: number;
  writerChecks?: {
    maxCalls: number; checks: string[]; defaultChecks: string[];
    /** Worst-case run time of these checks. */
    estimateMs(checks: string[]): number;
    /** Time kept back for final verification and grading. */
    reserveMs: number;
  };
}
interface WorkflowState { mode: WorkflowMode; discovery?: Promise<string>; priorActiveMs: number; initialActiveMs: number; requirement: string; route: RouteDecision; attempt: number; executionId: string; budget: WorkflowBudget; controller: AbortController; checking: boolean; operation?: Promise<GateResult>; checksOperation?: Promise<WriterChecksResponse>; checksCalls?: number }

export type RunStatus =
  | "starting"
  | "running"
  | "awaiting_approval"
  | "completed"
  | "rejected"
  | "cancelled"
  | "failed"
  | "timed_out"
  | "interrupted";

export class RuntimeError extends Error {
  constructor(message: string, public readonly code: string, public readonly statusCode: number, options?: ErrorOptions) {
    super(message, options);
  }
}
export class RuntimeConflictError extends RuntimeError {
  constructor(message = "The session already has an active run") { super(message, "session_busy", 409); }
}
export class RuntimeForbiddenError extends RuntimeError {
  constructor(message = "This action is not allowed for this user") { super(message, "approval_forbidden", 401); }
}
export class RuntimeNotFoundError extends RuntimeError {
  constructor(message = "Session or run not found") { super(message, "not_found", 404); }
}
export class RuntimeBusyError extends RuntimeError {
  constructor() { super("Agent runtime is busy", "runtime_busy", 429); }
}

export interface SessionInput {
  team_id: string;
  channel_id: string;
  thread_ts: string;
  user_id: string;
  prompt: string;
  model?: string;
  task_mode?: TaskMode;
  workflow_mode?: WorkflowMode;
  routing_text?: string;
  task_id?: string;
}

export interface RunRecord {
  /** Aggregate hash of prompts/*.md this run was built with (PROMPTS_VERSION). */
  prompts_version?: string;
  /** `prompt_id@hash` of each prompt the run's role uses. */
  prompts?: string[];
  task_mode?: TaskMode;
  workflow_mode?: WorkflowMode;
  workflow_requirement?: string;
  workflow_prompt?: string;
  traceparent?: string;
  interrupted_at?: string;
  suspended_ms?: number;
  prior_active_ms?: number;
  workflow_summary?: { revision: number; total: number; completed: number; unresolved?: number; agent_work_ms: number; queue_ms: number };
  budget?: ReturnType<WorkflowBudget["snapshot"]>;
  timing?: { wall_ms: number; active_ms: number; human_wait_ms: number };
  phase?: string;
  execution_status?: "running" | "succeeded" | "failed";
  /** run_checks calls the writer made in this run. */
  writer_checks_calls?: number;
  /** Whole milliseconds those calls took, summed. */
  writer_checks_ms?: number;
  /** How the latest writer execution ended (Pi stop reason classification). */
  execution_outcome?: RunOutcome;
  grader_findings?: Array<{ path: string; line: number; severity: string; reason: string }>;
  verification_status?: string;
  grader_status?: string;
  /** Why the last grade was a harness-made unknown, when it was. */
  grader_cause?: { code: string; message: string };
  publication_status?: string;
  /** Startup of a run without a workflow; workflow runs record it per attempt. */
  startup?: AttemptStartup;
  attempts?: Array<{ attempt: number; execution_id: string; startup?: AttemptStartup; candidate_hash?: string; verification_status?: string; grader_status?: string; artifact?: string; fixes?: FixResult[]; fixer_cause?: string;
    /** How long the gate's stages took for this attempt; `assert_unchanged_ms` only for the candidate that was delivered. */
    gate_timing?: Partial<GateTiming> & { assert_unchanged_ms?: number } }>;
  run_id: string;
  session_id: string;
  status: RunStatus;
  answer: string;
  owner_user_id: string;
  task_id?: string;
  baseline_commit?: string;
  capture_complete?: boolean | null;
  capture_reasons?: string[];
  provider?: string;
  model?: string;
  reasoning_effort?: string;
  routing?: RouteDecision;
  limits?: AgentLimits;
  estimated_cost_usd?: number;
  /** estimated_cost_usd split by who spent it: router, writer, repair, grader, planner, investigator roles. */
  cost_by_role?: Record<string, number>;
  /** Finished writer tool calls and how many of them errored, per tool name. */
  tool_summary?: Record<string, ToolCounts>;
  /** Model responses cut off at their output-token cap, per gateway role (`unknown` without one). */
  truncated_requests?: Record<string, number>;
  mcp_server?: string;
  mcp_tool?: string;
  mcp_repository?: string;
  mcp_latency_ms?: number;
  mcp_success?: boolean;
  mcp_error_code?: string | null;
  mcp_result_bytes?: number;
  mcp_summary?: {
    total_calls: number;
    failures: number;
    total_result_bytes: number;
    servers: Record<string, { calls: number; failures: number; total_latency_ms: number; result_bytes: number }>;
  };
  created_at: string;
  updated_at: string;
  tool_count: number;
  turn_count: number;
  /** Counts of the container's policy decisions (allow, block, approval) for this run. */
  policy_summary?: PolicySummary;
  /** Owner approvals this run asked for (tool writes, shell commands, delivery) and how they ended. */
  approvals?: ApprovalCounts;
  /** When the writer first started a write or edit tool call, for time-to-first-edit. */
  first_edit_at?: string;
  /** Computed once the run is terminal; see harness-metrics.ts. */
  harness_metrics?: HarnessMetrics;
  /** The newest MAX_RUN_EVENTS events; event cursors count from the first event ever recorded. */
  events: Array<Record<string, unknown>>;
  /** Oldest events dropped by the cap, so absolute cursor = events_truncated + index. */
  events_truncated?: number;
  /** Redacted, single-line, bounded task summary used as the commit subject. */
  task_summary?: string;
  changed_files?: string[];
  diff_stat?: string;
  branch?: string;
  commit?: string;
  cherry_pick?: string;
  error?: RunFailure;
  /** Host path of the archived patch of an undelivered run; never leaves the host (see publicRun). */
  patch_artifact?: string;
}

export interface ToolCounts { calls: number; errors: number }

/** Adds model spend to the run's total and to the role that spent it. */
function addCost(run: RunRecord, role: string, usd: number): void {
  run.estimated_cost_usd = (run.estimated_cost_usd ?? 0) + usd;
  if (usd > 0) { const roles = run.cost_by_role ??= {}; roles[role] = (roles[role] ?? 0) + usd; }
}

/** Tool names come from the model, so each is defined as an own key: `__proto__` must not reach the prototype. */
function countTool(summary: Record<string, ToolCounts>, tool: string, error: boolean): void {
  const counts = Object.hasOwn(summary, tool) ? summary[tool] : { calls: 0, errors: 0 };
  counts.calls += 1; counts.errors += error ? 1 : 0;
  Object.defineProperty(summary, tool, { value: counts, enumerable: true, writable: true, configurable: true });
}

/** The run as clients (HTTP, Slack, telemetry) see it: host artifact paths become a flag. */
export interface ApprovalCounts { requested: number; approved: number; rejected: number; expired: number; wait_ms: number }

export { MAX_RUN_EVENTS } from "./run-events.js";

/** Terminal runs are kept this long after their last update, in memory and in the state file. */
export const RUN_RETENTION_MS = 24 * 60 * 60 * 1000;

const DEFAULT_FALLBACK_MODEL = "openai/gpt-5.6-luna";

export function publicRun<T extends Partial<RunRecord>>(run: T): Omit<T, "patch_artifact"> & { patch_retained?: true } {
  const { patch_artifact, ...rest } = run;
  const shown = rest.attempts ? { ...rest, attempts: rest.attempts.map(({ artifact: _artifact, ...attempt }) => attempt) } : rest;
  return patch_artifact ? { ...shown, patch_retained: true } : shown;
}

/** Archives the worktree's change before rollback; resolves to the archive path, or undefined when nothing changed. */
export type PatchArchiver = (input: { run_id: string; worktree: string; baseline: string }) => Promise<string | undefined>;

export interface AgentProcess {
  queueMs?: number;
  prompt(runId: string, prompt: string, route: RouteDecision, taskMode?: TaskMode): void;
  /** Limits the process applies for this route, recorded on the run as `limits`. */
  limitsFor?(route: RouteDecision): AgentLimits | undefined;
  decide(rpcUiId: string, approved: boolean): void;
  /** Answers an extension UI dialog other than an approval (run_checks). */
  respondUi(rpcUiId: string, response: UiResponse): void;
  abort(runId: string): Promise<void>;
  /** Stops a writer kept for reuse; called before a run's change is committed or handed to approval. */
  release?(): Promise<void>;
  close(): Promise<void>;
  /** The host directory Pi keeps the session in; measured against the session quota while a run is active. */
  readonly sessionStatePath?: string;
}

interface Worktrees {
  /** Full patch against HEAD; delivery approval binds its digest when available. */
  patch?(path: string): Promise<string>;
  create(runId: string, trustedBase?: string): Promise<{ path: string; branch: string; baselineCommit: string; gitDir?: string }>;
  inspectDiff(path: string, limits: { maxFiles: number; maxBytes: number; maxSingleFileBytes: number }): Promise<{ files: string[]; bytes: number; stat: string }>;
  commit(path: string, message: string): Promise<string>;
  rollback(path: string, baseline: string): Promise<void>;
  remove(path: string): Promise<void>;
  /** Applies an archived patch to the clean worktree; throws PatchApplyError when it cannot. */
  applyPatch?(path: string, patchFile: string): Promise<void>;
}

interface SessionRecord {
  id: string;
  key: string;
  ownerUserId: string;
  modelRef: string;
  autoRouting: boolean;
  worktreePath: string;
  /** The session's own Git mirror; absent for sessions created before mirrors (shared metadata). */
  gitDir?: string;
  branch: string;
  baselineCommit: string;
  process: AgentProcess;
  /** Trusted callers (CI repair) gate delivery themselves. */
  skipDelivery?: boolean;
  /** Its `--continue` needs a seal; absent only on sessions restored from before seals were required. */
  sealRequired?: boolean;
  activeRunId?: string;
  closed: boolean;
  lastActivity: number;
}

export class CodingAgentOrchestrator {
  private readonly worktrees: Worktrees;
  private readonly startProcess: (session: { id: string; ownerUserId: string; worktreePath: string; gitDir?: string; modelRef: string; restored?: boolean; skipDelivery?: boolean; sealRequired?: boolean }, onEvent: (event: PublicRunEvent) => void) => Promise<AgentProcess>;
  private readonly maxActiveSessions: number;
  private readonly deadlineMs: number;
  private readonly availableModelRefs: Set<string>;
  private readonly stateStore?: RuntimeStateStore;
  private readonly router?: { route(text?: string, runId?: string): Promise<RouteDecision> };
  private readonly mcpRepository?: string;
  private readonly approvals: ApprovalStore;
  private readonly approvalLedger?: ApprovalLedger;
  private readonly sessions = new Map<string, SessionRecord>();
  private readonly threadSessions = new Map<string, string>();
  private readonly runs = new Map<string, RunRecord>();
  private readonly deadlines = new Map<string, ReturnType<typeof setTimeout>>();
  /** When each armed deadline fires and how long it was set for, keyed by its timer so it goes when the timer does. */
  private readonly deadlineClocks = new WeakMap<ReturnType<typeof setTimeout>, { endsAt: number; ms: number }>();
  private readonly diskWatches = new Map<string, Array<ReturnType<typeof setInterval>>>();
  private readonly diskQuota?: DiskQuota;
  private readonly sessionQuota?: DiskQuota;
  private readonly terminalClaims = new Set<string>();
  private readonly pendingThreadKeys = new Set<string>();
  private readonly pendingSessionIds = new Set<string>();
  private readonly closingSessionIds = new Set<string>();
  private readonly mcpToolStarts = new Map<string, number>();
  private startingSessions = 0;
  private readonly workflows = new Map<string, WorkflowState>();
  private readonly quality?: QualityServices;
  private readonly captureTraceContext?: (id: string) => string | undefined;
  private readonly requireVerification: boolean;
  private readonly archivePatch?: PatchArchiver;
  private readonly deliveryApproval?: DeliveryApprovalOptions;
  /** Runs waiting for the owner to approve their diff, with the approval and the digest it binds. */
  private readonly deliveries = new Map<string, { approvalId: string; digest: string }>();
  /** Text of the assistant message currently streaming, per run; replaced by the final answer. */
  private readonly streamingAnswers = new Map<string, string>();
  /** When each open approval was shown, for the run's approval wait time. */
  private readonly approvalOpened = new Map<string, number>();
  /** Terminal runs already reported to observers, keyed to the update they were reported at (resume revives runs). */
  private readonly observedFinal = new Map<string, string>();
  private persistTimer?: ReturnType<typeof setTimeout>;
  /** Long-poll waiters per run, woken by the next event. */
  private readonly eventWaiters = new Map<string, Set<() => void>>();
  private readonly runRetentionMs: number;

  private readonly captureState?: (runId: string) => { complete: boolean | null; reasons: string[] };
  private readonly observeRun?: (run: RunRecord) => void;
  private readonly observePolicy?: (runId: string, sessionId: string, decision: PolicyDecision) => void;
  private readonly observeLifecycle?: (runId: string, name: string, phase: "start" | "end", failed?: boolean, sessionId?: string) => void;
  /** Phases, repairs and limit hits, for the run's trace. */
  private readonly observeTrace?: (runId: string, signal: TraceSignal) => void;
  private readonly budgetStatus?: (runId: string) => { used_usd: number; limit_usd: number } | undefined;

  constructor(options: {
    captureState?: CodingAgentOrchestrator["captureState"];
    observeRun?: (run: RunRecord) => void;
    observePolicy?: CodingAgentOrchestrator["observePolicy"];
    observeLifecycle?: CodingAgentOrchestrator["observeLifecycle"];
    observeTrace?: CodingAgentOrchestrator["observeTrace"];
    worktrees: Worktrees;
    startProcess: CodingAgentOrchestrator["startProcess"];
    maxActiveSessions?: number;
    deadlineMs?: number;
    stateStore?: RuntimeStateStore;
    availableModelRefs?: string[];
    router?: { route(text?: string, runId?: string): Promise<RouteDecision> };
    mcpRepository?: string;
    quality?: QualityServices;
    captureTraceContext?: (id: string) => string | undefined;
    /** Production deployments refuse implement runs that no trusted profile can verify. */
    requireVerification?: boolean;
    /** Keeps the patch of every run that is rolled back instead of delivered, profile or not. */
    archivePatch?: PatchArchiver;
    /** Off by default: the owner approves the final diff before it is committed. */
    deliveryApproval?: DeliveryApprovalOptions;
    /** Measures each active run's worktree; a run over the quota fails as disk_quota_exceeded. */
    diskQuota?: DiskQuota;
    /** Measures each active run's Pi session directory; a run over the quota fails as session_quota_exceeded. */
    sessionQuota?: DiskQuota;
    /** Keeps pending delivery approvals across restarts; without it a restart fails them as delivery_interrupted. */
    approvalLedger?: ApprovalLedger;
    /** How long terminal runs stay readable after their last update; defaults to RUN_RETENTION_MS. */
    runRetentionMs?: number;
    /** Dollars spent of the host ledger budget that meters a run without a workflow budget, for its budget_status dialog. */
    budgetStatus?: CodingAgentOrchestrator["budgetStatus"];
  }) {
    this.captureState = options.captureState;
    this.observeRun = options.observeRun; this.observePolicy = options.observePolicy; this.observeLifecycle = options.observeLifecycle; this.observeTrace = options.observeTrace;
    this.worktrees = options.worktrees;
    this.startProcess = options.startProcess;
    this.maxActiveSessions = options.maxActiveSessions ?? 2;
    this.deadlineMs = options.deadlineMs ?? 15 * 60_000;
    this.diskQuota = options.diskQuota;
    this.sessionQuota = options.sessionQuota;
    this.availableModelRefs = new Set(options.availableModelRefs ?? listAgentModels().map((model) => model.ref));
    this.stateStore = options.stateStore;
    this.router = options.router;
    this.mcpRepository = options.mcpRepository;
    this.quality = options.quality;
    this.captureTraceContext = options.captureTraceContext;
    this.requireVerification = options.requireVerification === true;
    this.archivePatch = options.archivePatch;
    this.deliveryApproval = options.deliveryApproval;
    this.approvalLedger = options.approvalLedger;
    this.approvals = new ApprovalStore({ persistence: options.approvalLedger });
    this.runRetentionMs = options.runRetentionMs ?? RUN_RETENTION_MS;
    this.budgetStatus = options.budgetStatus;
    if (this.deliveryApproval && !this.worktrees.patch) throw new Error("Delivery approval needs worktrees.patch to bind the approved diff");
  }

  async restore(): Promise<void> {
    if (!this.stateStore) return;
    const state = await this.stateStore.load();
    for (const expired of this.stateStore.takeExpiredSessions()) {
      try {
        await this.quality?.archive?.({ run_id: `expired-${expired.id}`, worktree: expired.worktreePath, baseline: expired.baselineCommit, requirement: "Expired session", attempt: 0, signal: new AbortController().signal });
        await this.worktrees.remove(expired.worktreePath);
      } catch { /* Preserve isolated changes when evidence cannot be archived. */ }
    }
    for (const run of state.runs) {
      if (!["running", "awaiting_approval"].includes(run.status) && run.capture_complete === undefined) {
        const recovered = run.status === "interrupted" ? this.captureState?.(run.run_id) : undefined;
        run.capture_complete = recovered?.complete === false ? false : null;
        run.capture_reasons = recovered?.complete === false ? recovered.reasons : ["historical_capture_unknown"];
      }
      this.runs.set(run.run_id, run);
    }
    this.approvalLedger?.prune();
    const restoredDeliveries = new Set<string>();
    for (const saved of state.sessions) {
      if (saved.closed) continue;
      const latestRun = state.runs
        .filter((run) => run.session_id === saved.id)
        .sort((left, right) => Date.parse(left.updated_at) - Date.parse(right.updated_at))
        .at(-1);
      const pendingDelivery = latestRun?.status === "awaiting_approval" ? this.restorableDelivery(latestRun) : undefined;
      if (latestRun?.status === "awaiting_approval" && !pendingDelivery) interruptRestartedRun(latestRun, Date.now());
      if (latestRun?.status === "interrupted" && !(latestRun.workflow_mode === "structured" && this.quality?.canResume?.(latestRun.run_id))) {
        if (latestRun.attempts?.length && !this.quality) throw new Error("Interrupted verified workflow requires its trusted profile before recovery");
        await this.quality?.archive?.({ run_id: latestRun.run_id, worktree: saved.worktreePath, baseline: saved.baselineCommit, requirement: "Interrupted workflow", attempt: 0, signal: new AbortController().signal });
        await this.retainPatch(latestRun, saved.worktreePath, saved.baselineCommit);
        await this.worktrees.rollback(saved.worktreePath, saved.baselineCommit);
        if (latestRun.phase === "awaiting_delivery") {
          latestRun.error = { code: "delivery_interrupted", message: "The runtime restarted before the changes were delivered; the patch was kept" };
          this.updateRun(latestRun, "failed");
        }
      }
      let session!: SessionRecord;
      const modelRef = saved.modelRef ?? resolveAgentModel().ref;
      const process = await this.startProcess(
        { id: saved.id, ownerUserId: saved.ownerUserId, worktreePath: saved.worktreePath, ...(saved.gitDir ? { gitDir: saved.gitDir } : {}), modelRef, restored: true, ...(saved.skipDelivery ? { skipDelivery: true } : {}), ...(saved.sealRequired ? { sealRequired: true } : {}) },
        (event) => this.handleProcessEvent(session.id, event),
      );
      session = { ...saved, modelRef, autoRouting: saved.autoRouting === true, process };
      this.sessions.set(session.id, session);
      this.threadSessions.set(session.key, session.id);
      if (pendingDelivery && latestRun) {
        restoredDeliveries.add(latestRun.run_id);
        await this.resumeDelivery(session, latestRun, pendingDelivery);
      }
    }
    // A delivery whose session did not survive (closed or expired) cannot be delivered any more.
    for (const run of this.runs.values()) {
      if (run.status !== "awaiting_approval" || restoredDeliveries.has(run.run_id)) continue;
      interruptRestartedRun(run, Date.now());
      this.approvals.invalidateRun(run.run_id);
      const orphan = this.approvalLedger?.pendingDelivery(run.run_id);
      if (orphan) this.approvalLedger!.markUsed(orphan.id);
    }
    await this.persistState();
  }

  /** The ledger's pending approval for a run saved while waiting for delivery, when it still matches the card. */
  private restorableDelivery(run: RunRecord): PersistedApproval | undefined {
    if (run.phase !== "awaiting_delivery") return undefined;
    const approval = this.approvalLedger?.pendingDelivery(run.run_id);
    if (!approval || approval.userId !== run.owner_user_id) return undefined;
    const card = [...run.events].reverse().find((event) => event.type === "approval" && event.kind === "delivery");
    if (card?.approval_id !== approval.id || (card.delivery as { delivery_digest?: unknown } | undefined)?.delivery_digest !== approval.patchHash) return undefined;
    return approval;
  }

  /** Puts a restored delivery back on its persisted approval and expiry; one that expired while down fails now. */
  private async resumeDelivery(session: SessionRecord, run: RunRecord, approval: PersistedApproval): Promise<void> {
    this.approvals.restore(approval);
    this.deliveries.set(run.run_id, { approvalId: approval.id, digest: approval.patchHash });
    session.activeRunId = run.run_id;
    const remaining = approval.expiresAt - Date.now();
    if (remaining <= 0) {
      await this.expireDelivery(session, run, approval.id);
      return;
    }
    const expiry = setTimeout(() => this.background(this.expireDelivery(session, run, approval.id)), remaining);
    expiry.unref();
    this.deadlines.set(run.run_id, expiry);
  }

  async createSession(input: SessionInput, trustedBase?: string, trustedRunId?: string, trusted: { delivery?: "skip" } = {}): Promise<{ session_id: string; run_id: string; status: "starting" }> {
    if (this.stateStore?.healthy === false) throw new RuntimeError("Runtime control store unavailable", "control_unavailable", 503);
    const requestedAt = new Date().toISOString();
    validateSessionInput(input);
    const mode = this.requireWorkflowMode(input.workflow_mode);
    const task = this.requireTaskMode(input.task_mode);
    let requestedModel;
    try {
      // Auto-routing starts from the fallback model, which is always one this deployment configured.
      requestedModel = resolveAgentModel(input.model ?? this.fallbackModelRef());
    } catch (error) {
      throw new RuntimeError("Requested Agent model is not allowlisted", "invalid_model", 400, { cause: error });
    }
    if (!this.availableModelRefs.has(requestedModel.ref)) {
      throw new RuntimeError("Requested model provider is not configured", "provider_not_configured", 503);
    }
    const key = `${input.team_id}:${input.channel_id}:${input.thread_ts}`;
    const existingId = this.threadSessions.get(key);
    if (existingId) {
      const existing = this.sessions.get(existingId);
      if (existing && !existing.closed) {
        if (existing.ownerUserId !== input.user_id) throw new RuntimeForbiddenError("Only the session owner can submit prompts");
        if (input.model && (existing.autoRouting || existing.modelRef !== requestedModel.ref)) {
          throw new RuntimeConflictError("An existing Agent session cannot switch models");
        }
        return this.prompt(existing.id, input.prompt, input.user_id, input.routing_text, input.task_id, mode, task);
      }
    }
    if (this.pendingThreadKeys.has(key)) throw new RuntimeConflictError("This Slack thread is already creating a session");
    // A run waiting for its owner to deliver holds no container work, so it does not use a slot.
    const activeSessions = [...this.sessions.values()].filter((session) => !session.closed && session.activeRunId && !this.deliveries.has(session.activeRunId)).length;
    if (activeSessions + this.startingSessions >= this.maxActiveSessions) throw new RuntimeBusyError();

    const sessionId = randomUUID();
    const runId = trustedRunId ?? randomUUID();
    this.pendingThreadKeys.add(key);
    this.startingSessions += 1;
    try {
      this.quality?.prepare?.(runId, mode);
      const autoRouting = !input.model;
      this.notifyLifecycle(runId, "routing", "start", false, sessionId);
      const route = await this.selectRoute(autoRouting, requestedModel.ref, input.routing_text, runId);
      this.notifyLifecycle(runId, "routing", "end");
      this.notifyLifecycle(runId, "worktree_create", "start");
      const worktree = await this.worktrees.create(runId, trustedBase);
      this.notifyLifecycle(runId, "worktree_create", "end");
      let session!: SessionRecord;
      let process: AgentProcess;
      try {
        process = await this.startProcess(
          { id: sessionId, ownerUserId: input.user_id, worktreePath: worktree.path, ...(worktree.gitDir ? { gitDir: worktree.gitDir } : {}), modelRef: route.modelRef, ...(trusted.delivery === "skip" ? { skipDelivery: true } : {}), sealRequired: true },
          (event) => this.handleProcessEvent(session.id, event),
        );
      } catch (error) {
        try { await this.worktrees.remove(worktree.path); } catch { /* isolated cleanup is best effort */ }
        throw new RuntimeError("Agent container could not start", "container_start_failed", 502, { cause: error });
      }
      session = {
        id: sessionId,
        key,
        ownerUserId: input.user_id,
        modelRef: route.modelRef,
        autoRouting,
        worktreePath: worktree.path,
        ...(worktree.gitDir ? { gitDir: worktree.gitDir } : {}),
        branch: worktree.branch,
        baselineCommit: worktree.baselineCommit,
        process,
        ...(trusted.delivery === "skip" ? { skipDelivery: true } : {}),
        sealRequired: true,
        closed: false,
        lastActivity: Date.now(),
      };
      this.sessions.set(sessionId, session);
      this.threadSessions.set(key, sessionId);
      await this.startRun(session, runId, input.prompt, route, requestedAt, input.task_id, input.routing_text, mode, task);
      await this.persistState();
      return { session_id: sessionId, run_id: runId, status: "starting" };
    } catch (error) {
      this.notifyLifecycle(runId, "preparation", "end", true); throw error;
    } finally {
      this.pendingThreadKeys.delete(key);
      this.startingSessions -= 1;
    }
  }

  async prompt(sessionId: string, prompt: string, userId: string, routingText?: string, taskId?: string, requestedMode?: WorkflowMode, requestedTaskMode?: TaskMode): Promise<{ session_id: string; run_id: string; status: "starting" }> {
    if (this.stateStore?.healthy === false) throw new RuntimeError("Runtime control store unavailable", "control_unavailable", 503);
    const mode = this.requireWorkflowMode(requestedMode);
    const task = this.requireTaskMode(requestedTaskMode);
    const requestedAt = new Date().toISOString();
    const session = this.requireSession(sessionId);
    if (session.ownerUserId !== userId) throw new RuntimeForbiddenError("Only the session owner can submit prompts");
    if (session.activeRunId || this.pendingSessionIds.has(sessionId) || this.closingSessionIds.has(sessionId)) {
      throw new RuntimeConflictError();
    }
    if (!this.availableModelRefs.has(session.modelRef)) {
      throw new RuntimeError("Session model provider is not configured", "provider_not_configured", 503);
    }
    if (!prompt.trim()) throw new RuntimeError("prompt is required", "invalid_request", 400);
    validateTaskId(taskId);
    this.pendingSessionIds.add(sessionId);
    const runId = randomUUID();
    this.quality?.prepare?.(runId, mode);
    try {
      this.notifyLifecycle(runId, "routing", "start", false, sessionId);
      const route = await this.selectRoute(session.autoRouting, session.modelRef, routingText, runId);
      this.notifyLifecycle(runId, "routing", "end");
      if (session.autoRouting) session.modelRef = route.modelRef;
      await this.startRun(session, runId, prompt, route, requestedAt, taskId, routingText, mode, task);
      await this.persistState();
      return { session_id: sessionId, run_id: runId, status: "starting" };
    } finally {
      this.pendingSessionIds.delete(sessionId);
    }
  }

  /** Luna when it is configured, otherwise the first configured model; never a model this deployment cannot reach. */
  private fallbackModelRef(): string {
    return this.availableModelRefs.has(DEFAULT_FALLBACK_MODEL) ? DEFAULT_FALLBACK_MODEL : [...this.availableModelRefs][0] ?? DEFAULT_FALLBACK_MODEL;
  }

  private async selectRoute(autoRouting: boolean, modelRef: string, routingText?: string, runId?: string): Promise<RouteDecision> {
    if (!autoRouting) return { modelRef, effort: "max", source: "explicit" };
    const fallback = this.fallbackModelRef();
    let decision: RouteDecision;
    try {
      decision = this.router ? await this.router.route(routingText, runId)
        : { modelRef: fallback, effort: "max", source: "off" };
    } catch {
      return { modelRef: fallback, effort: "max", source: "fallback", reason: "jev_unavailable" };
    }
    if (!this.availableModelRefs.has(decision.modelRef)) {
      return { modelRef: fallback, effort: "max", source: "fallback", reason: "model_not_configured" };
    }
    return decision;
  }

  async markCaptureIncomplete(runId: string, reason: string): Promise<void> {
    const run = this.runs.get(runId);
    if (!run || run.capture_reasons?.includes(reason)) return;
    run.capture_complete = false;
    run.capture_reasons = [...(run.capture_reasons ?? []), reason];
    await this.persistState();
  }

  getRun(runId: string): RunRecord {
    const run = this.runs.get(runId);
    if (!run) throw new RuntimeNotFoundError("Run not found");
    return structuredClone(run);
  }

  findSession(input: { team_id: string; channel_id: string; thread_ts: string }): string | undefined {
    return this.threadSessions.get(`${input.team_id}:${input.channel_id}:${input.thread_ts}`);
  }

  lookupSession(input: { team_id: string; channel_id: string; thread_ts: string }): Record<string, unknown> | null {
    const sessionId = this.findSession(input);
    if (!sessionId) return null;
    const session = this.sessions.get(sessionId);
    if (!session || session.closed) return null;
    return {
      session_id: session.id,
      run_id: session.activeRunId,
      owner_user_id: session.ownerUserId,
      branch: session.branch,
      model_ref: session.modelRef,
      active: Boolean(session.activeRunId),
    };
  }

  async decide(runId: string, approvalId: string, userId: string, decision: "approve" | "reject"): Promise<void> {
    const run = this.runs.get(runId);
    if (!run) throw new RuntimeNotFoundError("Run not found");
    const session = this.requireSession(run.session_id);
    if (run.status !== "awaiting_approval" || session.activeRunId !== runId || this.terminalClaims.has(runId)) {
      throw new RuntimeConflictError("Run is not awaiting this approval");
    }
    const result = this.approvals.decide(approvalId, userId, decision, runId);
    if (result.code === "wrong_user") throw new RuntimeForbiddenError();
    if (result.code === "not_found") throw new RuntimeNotFoundError("Approval not found");
    if (result.code === "wrong_run" || result.code === "expired" || result.code === "already_used") {
      throw new RuntimeConflictError(`Approval is ${result.code.replace("_", " ")}`);
    }
    this.countApproval(run, approvalId, decision === "approve" ? "approved" : "rejected");
    if (this.deliveries.get(runId)?.approvalId === approvalId) {
      await this.decideDelivery(session, run, approvalId, decision);
      return;
    }
    if (decision === "reject" && !this.claimTerminal(run)) {
      throw new RuntimeConflictError("Run is already finalizing");
    }
    session.process.decide(result.approval!.toolCallId, decision === "approve");
    if (decision === "approve") {
      const workflow = this.workflows.get(runId);
      workflow?.budget.resume();
      if (workflow) this.armDeadline(session, run, workflow.budget.remainingMs());
      this.updateRun(run, "running");
      this.pushEvent(run, { type: "approval_decision", decision: "approved", approval_id: approvalId });
    } else {
      if (!await this.stopBeforeRollback(session, run)) {
        await this.persistState();
        return;
      }
      this.updateRun(run, "rejected");
      this.pushEvent(run, { type: "approval_decision", decision: "rejected", approval_id: approvalId });
      this.finishActiveRun(session, runId);
      await this.safeRollback(session, run);
    }
    await this.persistState();
  }

  async cancel(runId: string, userId: string): Promise<void> {
    const run = this.runs.get(runId);
    if (!run) throw new RuntimeNotFoundError("Run not found");
    if (run.owner_user_id !== userId) throw new RuntimeForbiddenError();
    if (isTerminal(run.status)) throw new RuntimeConflictError("Run is already terminal");
    const session = this.requireSession(run.session_id);
    if (!this.claimTerminal(run)) throw new RuntimeConflictError("Run is already finalizing");
    if (this.deliveries.delete(runId)) {
      await this.failClaimedRun(session, run, { code: "delivery_rejected", message: "The owner cancelled the run before delivery; the patch was kept" });
      return;
    }
    if (!await this.stopBeforeRollback(session, run)) {
      await this.persistState();
      return;
    }
    this.updateRun(run, "cancelled");
    this.finishActiveRun(session, runId);
    await this.safeRollback(session, run);
    await this.persistState();
  }

  async closeSession(sessionId: string, userId: string): Promise<void> {
    const session = this.requireSession(sessionId);
    if (session.ownerUserId !== userId) throw new RuntimeForbiddenError();
    if (this.pendingSessionIds.has(sessionId)) {
      throw new RuntimeConflictError("Session is starting a prompt");
    }
    if (this.closingSessionIds.has(sessionId)) throw new RuntimeConflictError("Session is already closing");
    this.closingSessionIds.add(sessionId);
    try {
      if (session.activeRunId) await this.cancel(session.activeRunId, userId);
      await session.process.close();
      await this.worktrees.remove(session.worktreePath);
      session.closed = true;
      this.threadSessions.delete(session.key);
      await this.persistState();
    } finally {
      this.closingSessionIds.delete(sessionId);
    }
  }

  /** Events after an absolute cursor; a cursor behind the cap resumes at the oldest event kept. */
  listEvents(runId: string, after = 0): Array<Record<string, unknown>> {
    return eventsAfter(this.requireRun(runId), after).events;
  }

  /** Long-poll for events after `after`: returns at once when there are some, else on the next event, timeout or abort. */
  async waitForEvents(runId: string, after: number, waitMs: number, signal?: AbortSignal): Promise<{ events: Array<Record<string, unknown>>; offset: number }> {
    const run = this.requireRun(runId);
    const ready = eventsAfter(run, after);
    if (ready.events.length || waitMs <= 0 || isTerminal(run.status) || signal?.aborted) return ready;
    await new Promise<void>((resolve) => {
      const waiters = this.eventWaiters.get(runId) ?? new Set<() => void>();
      this.eventWaiters.set(runId, waiters);
      const wake = () => {
        clearTimeout(timer);
        signal?.removeEventListener("abort", wake);
        waiters.delete(wake);
        if (!waiters.size && this.eventWaiters.get(runId) === waiters) this.eventWaiters.delete(runId);
        resolve();
      };
      // Not unref'd: the wait is bounded (the route caps it at 30 s) and must resolve even with nothing else pending.
      const timer = setTimeout(wake, waitMs);
      waiters.add(wake);
      signal?.addEventListener("abort", wake, { once: true });
    });
    const current = this.runs.get(runId);
    return current ? eventsAfter(current, after) : { events: [], offset: Math.max(0, after) };
  }

  private requireRun(runId: string): RunRecord {
    const run = this.runs.get(runId);
    if (!run) throw new RuntimeNotFoundError("Run not found");
    return run;
  }

  private pushEvent(run: RunRecord, event: Record<string, unknown>): void {
    appendRunEvent(run, event);
    this.wakeEventWaiters(run.run_id);
  }

  private wakeEventWaiters(runId: string): void {
    for (const wake of [...this.eventWaiters.get(runId) ?? []]) wake();
  }

  /** Drops terminal runs past retention; an interrupted run stays while its open session may resume it. */
  private pruneRuns(now = Date.now()): void {
    const cutoff = now - this.runRetentionMs;
    const openSessions = new Set<string>();
    const activeRuns = new Set<string>();
    for (const session of this.sessions.values()) {
      if (!session.closed) openSessions.add(session.id);
      if (session.activeRunId) activeRuns.add(session.activeRunId);
    }
    for (const [runId, run] of this.runs) {
      // An unparseable timestamp is kept, as the state store does on load.
      if (!isTerminal(run.status) || !(Date.parse(run.updated_at) < cutoff) || activeRuns.has(runId)) continue;
      if (run.status === "interrupted" && openSessions.has(run.session_id)) continue;
      this.runs.delete(runId);
      this.observedFinal.delete(runId);
      this.streamingAnswers.delete(runId);
      this.terminalClaims.delete(runId);
      this.wakeEventWaiters(runId);
    }
  }

  private async startRun(session: SessionRecord, runId: string, prompt: string, route: RouteDecision, requestedAt: string, taskId?: string, requirement?: string, mode: WorkflowMode = "single", task: TaskMode = "implement"): Promise<void> {
    const model = resolveAgentModel(route.modelRef);
    const run: RunRecord = {
      run_id: runId,
      workflow_mode: mode,
      task_mode: task,
      ...promptTelemetry(task === "discuss" ? "discussion" : "implementation"),
      ...(mode === "structured" ? { workflow_requirement: requirement ?? prompt, workflow_prompt: prompt } : {}),
      session_id: session.id,
      status: "running",
      answer: "",
      owner_user_id: session.ownerUserId,
      task_id: taskId,
      baseline_commit: session.baselineCommit,
      provider: model.provider,
      model: model.id,
      reasoning_effort: route.effort,
      routing: route,
      estimated_cost_usd: route.jevCostUsd ?? 0,
      ...(route.jevCostUsd ? { cost_by_role: { router: route.jevCostUsd } } : {}),
      created_at: requestedAt,
      updated_at: requestedAt,
      tool_count: 0,
      turn_count: 0,
      events: [{ type: "status", status: "starting" }],
      branch: session.branch,
    };
    const summary = summarizeTask(requirement ?? prompt);
    if (summary) run.task_summary = summary;
    const limits = session.process.limitsFor?.(route);
    if (limits) run.limits = limits;
    if (task === "implement" && !this.quality) run.verification_status = "unverified";
    if (task === "discuss") {
      run.phase = "discussing"; run.execution_status = "running";
      run.verification_status = "not_applicable"; run.grader_status = "not_applicable"; run.publication_status = "not_applicable";
    }
    this.runs.set(runId, run);
    session.activeRunId = runId;
    session.lastActivity = Date.now();
    this.notifyRun(run);
    try {
    if (this.quality) {
      const priorActiveMs = this.quality.elapsedMs?.(runId) ?? 0;
      if (mode === 'structured') run.prior_active_ms = priorActiveMs;
      const initialActiveMs = priorActiveMs + Math.max(0, Date.now() - Date.parse(requestedAt));
      const limits = mode === "structured" ? this.quality.structured! : this.quality;
      const workflow: WorkflowState = { mode, priorActiveMs, initialActiveMs, requirement: requirement ?? prompt, route, attempt: 1, executionId: randomUUID(), budget: new WorkflowBudget(limits.maxCostUsd, (limits.activeTimeoutMs ?? this.deadlineMs) - initialActiveMs), controller: new AbortController(), checking: false };
      workflow.budget.report(route.jevCostUsd ?? 0);
      this.quality.open?.(runId, route.jevCostUsd ?? 0);
      this.workflows.set(runId, workflow);
      run.execution_status = "running"; run.publication_status = task === "discuss" ? "not_applicable" : "local_only"; run.phase = task === "discuss" ? "discussing" : "implementing"; run.verification_status = task === "discuss" ? "not_applicable" : "pending"; run.grader_status = task === "discuss" ? "not_applicable" : "pending"; run.attempts = [];
    }
    // Persist the busy state and exact execution identity before launching any model work.
    await this.persistState();
    const workflow = this.workflows.get(runId);
    if (isTerminal(run.status) || this.terminalClaims.has(runId)) return;
    if (workflow?.mode === 'structured') this.launchDiscovery(session, run, workflow, prompt.trim());
    else if (workflow) await this.startExecution(session, run, workflow, prompt.trim());
    else session.process.prompt(runId, prompt.trim(), route, task);
    if (!isTerminal(run.status)) { this.armDeadline(session, run, this.workflows.get(runId)?.budget.remainingMs() ?? this.deadlineMs); this.watchDisk(session, run); }
    } catch (error) {
      if (this.stateStore?.healthy !== false && !isTerminal(run.status) && !this.terminalClaims.has(runId)) await this.failRun(session, run, { code: "execution_start_failed", message: "Execution could not start within its configured controls" });
      throw error;
    }
  }

  private requireTaskMode(value: unknown): TaskMode {
    let task: TaskMode;
    try { task = taskMode(value); } catch { throw new RuntimeError("Invalid task_mode; expected discuss or implement", "invalid_request", 400); }
    if (task === "implement" && this.requireVerification && !this.quality) {
      throw new RuntimeError("Implement runs require a trusted verification profile; use discuss mode", "verification_profile_required", 422);
    }
    return task;
  }

  private requireWorkflowMode(value: unknown): WorkflowMode {
    let mode: WorkflowMode;
    try { mode = workflowMode(value); } catch { throw new RuntimeError('Invalid workflow_mode', 'invalid_request', 400); }
    if (mode === 'structured' && (!this.quality?.structured?.enabled || !this.quality.discover)) throw new RuntimeError('Structured workflow requires an enabled trusted profile', 'workflow_setup_required', 503);
    return mode;
  }

  private launchDiscovery(session: SessionRecord, run: RunRecord, state: WorkflowState, prompt: string) {
    this.setPhase(run, 'planning');
    state.discovery = this.quality!.discover!({ run_id: run.run_id, owner: run.owner_user_id, worktree: session.worktreePath, baseline: session.baselineCommit, requirement: state.requirement, attempt: 0, signal: state.controller.signal, initial_active_ms: state.initialActiveMs,
      degraded: event => { if (isTerminal(run.status) || this.terminalClaims.has(run.run_id)) return; this.pushEvent(run, { ...event }); this.persistSoon(); } });
    void state.discovery.then(async evidence => {
      state.controller.signal.throwIfAborted();
      if (isTerminal(run.status) || this.terminalClaims.has(run.run_id)) return;
      this.quality!.writerStarted?.(run.run_id);
      this.setPhase(run, run.task_mode === 'discuss' ? 'discussing' : 'implementing'); await this.persistState();
      await this.startExecution(session, run, state, `${prompt}\n\n${evidence}`);
    }).catch(async (error: unknown) => {
      const cause = failureCause(error);
      if (!isTerminal(run.status) && !this.terminalClaims.has(run.run_id)) await this.failRun(session, run, { code: 'investigation_unknown', message: 'Required investigation could not complete; evidence retained', ...(cause ? { cause_code: cause } : {}) });
    });
  }

  /** Starts a new run on the session with a terminal run's retained patch applied to its clean worktree. */
  async resumeFromPatch(runId: string, userId: string): Promise<{ session_id: string; run_id: string; status: "starting" }> {
    const run = this.requireRun(runId);
    if (run.owner_user_id !== userId) throw new RuntimeError("Only the run owner can resume from its patch", "patch_forbidden", 403);
    if (!isTerminal(run.status)) throw new RuntimeConflictError("Run is still active");
    if (!run.patch_artifact) throw new RuntimeError("No patch was retained for this run", "patch_not_found", 404);
    if (!this.worktrees.applyPatch) throw new RuntimeError("Resuming from a patch is unavailable", "patch_resume_unavailable", 503);
    const session = this.requireSession(run.session_id);
    if (session.activeRunId || this.pendingSessionIds.has(session.id) || this.closingSessionIds.has(session.id)) throw new RuntimeConflictError();
    this.pendingSessionIds.add(session.id);
    try { await this.worktrees.applyPatch(session.worktreePath, run.patch_artifact); }
    catch (error) {
      if (error instanceof PatchApplyError) throw new RuntimeError(error.message, error.code, 409, { cause: error });
      throw error;
    } finally { this.pendingSessionIds.delete(session.id); }
    // prompt() claims the session synchronously, so nothing can start a run between the apply and it.
    try {
      return await this.prompt(session.id, resumeFromPatchPrompt(run), userId, run.workflow_requirement, run.task_id, run.workflow_mode, run.task_mode);
    } catch (error) {
      if (!session.activeRunId) await this.worktrees.rollback(session.worktreePath, session.baselineCommit).catch(() => undefined);
      throw error;
    }
  }

  tasks(runId: string): WorkflowNode[] { this.getRun(runId); return this.quality?.tasks?.(runId) ?? []; }

  async resume(runId: string, user: string) {
    const run = this.runs.get(runId); if (!run) throw new RuntimeNotFoundError();
    if (run.owner_user_id !== user) throw new RuntimeForbiddenError();
    this.requireWorkflowMode(run.workflow_mode);
    if (run.workflow_mode !== 'structured' || run.status !== 'interrupted' || !this.quality?.canResume?.(runId)) throw new RuntimeConflictError('Only interrupted read-only workflow stages can resume');
    const session = this.requireSession(run.session_id);
    if (session.activeRunId || this.pendingSessionIds.has(session.id) || this.closingSessionIds.has(session.id)) throw new RuntimeConflictError();
    if (session.baselineCommit !== run.baseline_commit) throw new RuntimeConflictError('Baseline changed; start a new task');
    this.pendingSessionIds.add(session.id);
    try { await this.quality.validateResume?.({ run_id: runId, worktree: session.worktreePath, baseline: session.baselineCommit, requirement: run.workflow_requirement ?? '', attempt: 0, signal: new AbortController().signal }); }
    catch { throw new RuntimeConflictError('Workflow identity or artifacts changed; start a new task'); }
    finally { this.pendingSessionIds.delete(session.id); }
    const limits = this.quality.structured!;
    const consumed = Math.max(this.quality.resumeElapsed?.(runId) ?? 0,(run.timing?.active_ms ?? 0) + (run.prior_active_ms ?? 0));
    if (consumed >= limits.activeTimeoutMs) throw new RuntimeConflictError('Workflow time budget exhausted');
    const state: WorkflowState = { mode: 'structured', priorActiveMs: run.prior_active_ms ?? 0, initialActiveMs: consumed, requirement: '', route: run.routing!, attempt: 1, executionId: randomUUID(), budget: new WorkflowBudget(limits.maxCostUsd, limits.activeTimeoutMs - consumed), controller: new AbortController(), checking: false };
    state.budget.report(run.estimated_cost_usd ?? 0);
    const saved = this.quality.tasks?.(runId); if (!saved?.length) throw new RuntimeConflictError('Workflow artifacts missing');
    state.requirement = run.workflow_requirement ?? '';
    if (!state.requirement) throw new RuntimeConflictError('Workflow requirement missing');
    this.terminalClaims.delete(runId); this.workflows.set(runId,state); session.activeRunId = runId;
    run.suspended_ms = (run.suspended_ms ?? 0) + Math.max(0, Date.now() - Math.max(this.quality.resumeCheckpoint?.(runId) ?? 0,Date.parse(run.interrupted_at ?? run.updated_at)));
    run.status = 'running'; run.updated_at = new Date().toISOString();
    run.execution_status = 'running'; run.verification_status = run.task_mode === 'discuss' ? 'not_applicable' : 'pending'; run.grader_status = run.task_mode === 'discuss' ? 'not_applicable' : 'pending';
    this.notifyLifecycle(runId,'resume','start',false,session.id);
    run.traceparent = this.captureTraceContext?.(runId) ?? run.traceparent;
    this.notifyLifecycle(runId,'resume','end',false,session.id);
    await this.persistState(); this.launchDiscovery(session,run,state,run.workflow_prompt ?? state.requirement);
    this.armDeadline(session,run,state.budget.remainingMs());
    return { run_id: runId, session_id: session.id, status: 'starting' as const };
  }

  async qualityPhase(runId: string, phase: string, cost = 0, role = phase): Promise<void> {
    const run = this.runs.get(runId); const workflow = this.workflows.get(runId);
    if (!run || !workflow || isTerminal(run.status)) return;
    workflow.budget.report(cost); addCost(run, role, cost);
    this.setPhase(run, phase); await this.persistState(); workflow.budget.check();
  }

  /** The gateway saw a response of one of this run's executions cut off at its output cap; it may arrive after the run ended. */
  async recordTruncation(runId: string, role: string | undefined, executionId: string): Promise<void> {
    const run = this.runs.get(runId);
    if (!run) return;
    const key = role ?? "unknown";
    const counts = run.truncated_requests ??= {};
    counts[key] = (counts[key] ?? 0) + 1;
    this.pushEvent(run, { type: "model_output_truncated", role: key, execution_id: executionId });
    if (isTerminal(run.status)) run.harness_metrics = computeHarnessMetrics(run);
    await this.persistState();
  }

  private armDeadline(session: SessionRecord, run: RunRecord, ms: number): void {
    const previous = this.deadlines.get(run.run_id); if (previous) clearTimeout(previous);
    const runId = run.run_id;
    const deadline = setTimeout(() => this.background(this.timeoutRun(session, run)), ms);
    deadline.unref();
    this.deadlines.set(runId, deadline);
    this.deadlineClocks.set(deadline, { endsAt: Date.now() + ms, ms });
  }

  /** The run's active time once less than SHORT_TIME_SHARE of it is left; until then budget_status carries dollars only. */
  private shortActiveTime(run: RunRecord): { used_ms: number; limit_ms: number } | undefined {
    const time = this.activeTime(run);
    return time && time.left < SHORT_TIME_SHARE * time.limit ? { used_ms: time.limit - time.left, limit_ms: time.limit } : undefined;
  }

  /** The run's active-time budget and what is left of it: its workflow budget's, or else its deadline's. */
  private activeTime(run: RunRecord): { limit: number; left: number } | undefined {
    const workflow = this.workflows.get(run.run_id);
    // The workflow budget holds what was left when it started; the run's budget also counts what came before.
    if (workflow) return { limit: workflow.initialActiveMs + workflow.budget.limitMs, left: workflow.budget.remainingMs() };
    const timer = this.deadlines.get(run.run_id);
    const clock = timer && this.deadlineClocks.get(timer);
    return clock && { limit: clock.ms, left: Math.max(0, clock.endsAt - Date.now()) };
  }

  /**
   * Neither the writable worktree nor Pi's session directory has a filesystem quota, so the host measures
   * both while the run is active. A discussion's worktree is mounted read-only; its session is not.
   */
  private watchDisk(session: SessionRecord, run: RunRecord): void {
    if (this.diskWatches.has(run.run_id)) return;
    const watches: Array<ReturnType<typeof setInterval>> = [];
    const worktreeQuota = this.diskQuota, sessionQuota = this.sessionQuota, sessionPath = session.process.sessionStatePath;
    if (worktreeQuota && run.task_mode !== "discuss") {
      watches.push(this.watchDirectory(session, run, worktreeQuota, session.worktreePath, { code: "disk_quota_exceeded", message: `The worktree grew past its ${Math.round(worktreeQuota.bytes / 1024 ** 2)} MiB quota; changes were not delivered` }));
    }
    if (sessionQuota && sessionPath) {
      watches.push(this.watchDirectory(session, run, sessionQuota, sessionPath, { code: "session_quota_exceeded", message: `The agent session grew past its ${Math.round(sessionQuota.bytes / 1024 ** 2)} MiB quota; changes were not delivered` }));
    }
    if (watches.length) this.diskWatches.set(run.run_id, watches);
  }

  private watchDirectory(session: SessionRecord, run: RunRecord, quota: DiskQuota, directory: string, failure: RunFailure): ReturnType<typeof setInterval> {
    let measuring = false;
    const watch = setInterval(() => {
      if (measuring) return;
      measuring = true;
      quota.usage(directory).then(bytes => {
        if (bytes <= quota.bytes || isTerminal(run.status) || this.terminalClaims.has(run.run_id)) return;
        return this.failRun(session, run, failure);
      }, () => undefined).finally(() => { measuring = false; });
    }, quota.intervalMs);
    watch.unref();
    return watch;
  }

  private stopDiskWatch(runId: string): void {
    for (const watch of this.diskWatches.get(runId) ?? []) clearInterval(watch);
    this.diskWatches.delete(runId);
  }

  private async startExecution(session: SessionRecord, run: RunRecord, state: WorkflowState, prompt: string) {
    state.budget.check();
    run.execution_status = "running"; run.answer = "";
    run.attempts!.push({ attempt: state.attempt, execution_id: state.executionId });
    await this.persistState();
    if (state.controller.signal.aborted || isTerminal(run.status) || this.terminalClaims.has(run.run_id)) return;
    await this.quality!.execution(state.executionId, run.run_id, run.task_mode === "discuss" ? "discussion" : "implementation", state.attempt, "start");
    session.process.prompt(state.executionId, prompt, state.route, run.task_mode ?? "implement");
  }

  private handleProcessEvent(sessionId: string, event: PublicRunEvent): void {
    const session = this.sessions.get(sessionId);
    if (!session?.activeRunId) return;
    const run = this.runs.get(session.activeRunId);
    if (!run || isTerminal(run.status)) return;
    if (event.type === "container_reuse_failed") {
      this.pushEvent(run, event);
      this.persistSoon();
      return;
    }
    if (event.type === "startup") {
      const attempt = run.attempts?.at(-1);
      if (attempt) attempt.startup = event.startup; else run.startup = event.startup;
      this.persistSoon();
      return;
    }
    if (event.type === "usage") {
      const state = this.workflows.get(run.run_id); state?.budget.report(event.cost_usd);
      addCost(run, state && state.attempt > 1 ? "repair" : "writer", event.cost_usd);
      this.persistSoon();
      if (state && state.budget.estimatedUsd > state.budget.limitUsd) this.background(this.failRun(session, run, { code: "workflow_budget_exhausted", message: "Model budget exhausted" }));
      return;
    }
    if (event.type === "turn") {
      run.turn_count += 1;
      this.persistSoon();
      return;
    }
    if (event.type === "policy_decision") {
      // Counted, not stored: one run can make hundreds of decisions.
      const { type: _type, ...decision } = event;
      run.policy_summary = summarizePolicy(run.policy_summary, decision);
      try { this.observePolicy?.(run.run_id, run.session_id, decision); } catch { /* monitoring cannot fail agent runs */ }
      this.persistSoon();
      return;
    }
    if (event.type === "approval") {
      const state = this.workflows.get(run.run_id);
      if (state) { state.budget.pause(); const timer = this.deadlines.get(run.run_id); if (timer) clearTimeout(timer); this.armDeadline(session, run, 300_000); }
      const approval = this.approvals.create({
        runId: run.run_id,
        toolCallId: event.approval_id,
        userId: run.owner_user_id,
        action: `${event.title}\n${event.detail}`,
      });
      this.countApproval(run, approval.id, "requested");
      this.updateRun(run, "awaiting_approval");
      this.pushEvent(run, { ...event, approval_id: approval.id, expires_at: new Date(approval.expiresAt).toISOString() });
      this.persistInBackground();
      return;
    }
    if (event.type === "checks_request") {
      this.background(this.answerChecks(session, run, event));
      return;
    }
    if (event.type === "budget_request") {
      // Only budget figures cross the dialog. A run without a workflow budget is metered by the host ledger.
      const budget = this.workflows.get(run.run_id)?.budget;
      let usd: { used_usd: number; limit_usd: number } | undefined;
      try { usd = budget ? { used_usd: budget.estimatedUsd, limit_usd: budget.limitUsd } : this.budgetStatus?.(run.run_id); }
      catch { /* The gateway still enforces the budget; the writer only misses a notice. */ }
      session.process.respondUi(event.request_id, { value: JSON.stringify({ ...(usd ?? { unavailable: true }), ...this.shortActiveTime(run) }) });
      return;
    }
    if (event.type === "tool") {
      if (event.phase === "start") run.tool_count += 1;
      if (event.phase === "end") countTool(run.tool_summary ??= {}, event.tool, event.is_error === true);
      if (event.phase === "start" && (event.tool === "write" || event.tool === "edit")) run.first_edit_at ??= new Date().toISOString();
      const mcpMatch = /^mcp__([^_]+)__(.+)$/.exec(event.tool);
      const mcpServer = mcpMatch?.[1];
      const mcpTool = mcpMatch?.[2];
      if (mcpTool && mcpServer) {
        const timingKey = `${sessionId}:${event.tool_call_id}`;
        if (event.phase === "start") this.mcpToolStarts.set(timingKey, Date.now());
        const started = this.mcpToolStarts.get(timingKey);
        if (event.phase === "end") this.mcpToolStarts.delete(timingKey);
        run.mcp_server = mcpServer;
        run.mcp_tool = mcpTool;
        if (mcpServer === "github" && this.mcpRepository) run.mcp_repository = this.mcpRepository;
        if (event.phase === "end") {
          run.mcp_latency_ms = started === undefined ? 0 : Math.max(0, Date.now() - started);
          run.mcp_success = event.is_error !== true;
          run.mcp_error_code = event.is_error === true ? "tool_error" : null;
          run.mcp_result_bytes = event.result_bytes ?? 0;
          const summary = run.mcp_summary ??= { total_calls: 0, failures: 0, total_result_bytes: 0, servers: {} };
          const serverSummary = summary.servers[mcpServer] ??= { calls: 0, failures: 0, total_latency_ms: 0, result_bytes: 0 };
          summary.total_calls += 1;
          summary.failures += event.is_error === true ? 1 : 0;
          summary.total_result_bytes += event.result_bytes ?? 0;
          serverSummary.calls += 1;
          serverSummary.failures += event.is_error === true ? 1 : 0;
          serverSummary.total_latency_ms += run.mcp_latency_ms;
          serverSummary.result_bytes += event.result_bytes ?? 0;
        }
        this.pushEvent(run, {
          type: "mcp",
          phase: event.phase,
          server: mcpServer,
          tool: mcpTool,
          ...(mcpServer === "github" && this.mcpRepository ? { repository: this.mcpRepository } : {}),
          ...(event.phase === "end" ? { success: event.is_error !== true } : {}),
        });
      } else {
        this.pushEvent(run, event);
      }
      this.persistSoon();
      return;
    }
    if (event.type === "answer_delta") {
      const text = (this.streamingAnswers.get(run.run_id) ?? "") + event.text;
      this.streamingAnswers.set(run.run_id, text);
      run.answer = text;
      this.persistSoon();
      return;
    }
    if (event.type === "answer") {
      this.streamingAnswers.delete(run.run_id);
      run.answer = event.text;
      this.pushEvent(run, event);
      this.persistSoon();
      return;
    }
    if (event.type === "error") {
      this.background(this.failRun(session, run, { code: event.code, message: event.message, ...(event.stderr_tail ? { stderr_tail: event.stderr_tail } : {}) }));
      return;
    }
    if (event.type === "settled") {
      run.execution_outcome = event.outcome;
      if (event.outcome !== "completed") {
        if (this.workflows.has(run.run_id)) run.execution_status = "failed";
        this.background(this.failRun(session, run, settleFailure(event)));
        return;
      }
      if (this.workflows.has(run.run_id)) run.execution_status = "succeeded";
      this.background(this.completeRun(session, run));
    }
  }

  /** Runs the writer's run_checks request within its per-run limits and answers the dialog. */
  private async answerChecks(session: SessionRecord, run: RunRecord, event: Extract<PublicRunEvent, { type: "checks_request" }>): Promise<void> {
    const respond = (response: WriterChecksResponse) => session.process.respondUi(event.request_id, { value: JSON.stringify(response) });
    const workflow = this.workflows.get(run.run_id);
    const writer = this.quality?.writerChecks;
    if (run.task_mode === "discuss" || !workflow || !this.quality?.runChecks || !writer) { respond(rejected("unavailable", "run_checks needs a trusted verification profile and is not available in this run")); return; }
    if (workflow.checksOperation) { respond(rejected("busy", "A run_checks call is already running; wait for its result")); return; }
    const calls = workflow.checksCalls ?? 0;
    if (calls >= writer.maxCalls) { respond(rejected("max_calls", `run_checks may be called at most ${writer.maxCalls} times per run`)); return; }
    const names = event.checks?.length ? event.checks : writer.defaultChecks;
    const windowMs = workflow.budget.remainingMs() - writer.reserveMs;
    // Enough room for the requested checks, or at least a minute to run them clamped to the window.
    if (windowMs < Math.min(MIN_CHECKS_WINDOW_MS, writer.estimateMs(names))) { respond(rejected("insufficient_time_budget", "Not enough time left to run checks and still verify the final result; finish without them")); return; }
    workflow.checksCalls = calls + 1; run.writer_checks_calls = workflow.checksCalls;
    this.pushEvent(run, { type: "checks", phase: "start", checks: names });
    this.persistSoon();
    const operation = this.quality.runChecks({ run_id: run.run_id, worktree: session.worktreePath, baseline: session.baselineCommit, ...(event.checks ? { checks: event.checks } : {}), signal: workflow.controller.signal, deadlineMs: windowMs });
    workflow.checksOperation = operation;
    const checksStarted = performance.now();
    try {
      const response = await operation;
      if (workflow.controller.signal.aborted || isTerminal(run.status) || this.terminalClaims.has(run.run_id)) return;
      this.pushEvent(run, { type: "checks", phase: "end", status: response.status });
      respond(response);
    } catch {
      if (workflow.controller.signal.aborted || isTerminal(run.status) || this.terminalClaims.has(run.run_id)) return;
      this.pushEvent(run, { type: "checks", phase: "end", status: "unknown" });
      respond({ status: "unknown", reason: "run_checks_failed", checks: [], report: "The checks could not run. Continue; the final verification still runs." });
    } finally {
      if (workflow.checksOperation === operation) workflow.checksOperation = undefined;
      run.writer_checks_ms = (run.writer_checks_ms ?? 0) + elapsedMs(checksStarted);
      // A cancelled or timed-out run is terminal before its checks stop; its metrics were computed without them.
      if (isTerminal(run.status)) run.harness_metrics = computeHarnessMetrics(run);
      this.persistSoon();
    }
  }

  private async completeDiscussion(session: SessionRecord, run: RunRecord): Promise<void> {
    const workflow = this.workflows.get(run.run_id);
    if (workflow?.checking || isTerminal(run.status) || this.terminalClaims.has(run.run_id)) return;
    if (workflow) workflow.checking = true;
    try {
      if (workflow) {
        await this.quality!.execution(workflow.executionId, run.run_id, "discussion", workflow.attempt, "end", session.process.queueMs);
        workflow.budget.check();
      }
      const diff = await this.worktrees.inspectDiff(session.worktreePath, DEFAULT_DIFF_LIMITS);
      if (isTerminal(run.status) || this.terminalClaims.has(run.run_id) || workflow?.controller.signal.aborted) return;
      if (diff.files.length || diff.bytes) {
        await this.failRun(session, run, { code: "discussion_workspace_changed", message: "Read-only discussion produced unexpected changes; delivery blocked" }); return;
      }
      if (!this.claimTerminal(run)) return;
      run.changed_files = []; run.phase = "completed";
      run.verification_status = "not_applicable"; run.grader_status = "not_applicable"; run.publication_status = "not_applicable";
      this.updateRun(run, "completed"); this.finishActiveRun(session, run.run_id);
      await this.persistState();
    } catch {
      if (!isTerminal(run.status) && !this.terminalClaims.has(run.run_id)) await this.failRun(session, run, { code: "discussion_completion_failed", message: "Read-only completion checks could not finish" });
    }
  }

  private async completeRun(session: SessionRecord, run: RunRecord): Promise<void> {
    if (run.task_mode === "discuss") { await this.completeDiscussion(session, run); return; }
    const workflow = this.workflows.get(run.run_id);
    if (workflow && this.quality) {
      if (workflow.checking || this.terminalClaims.has(run.run_id) || isTerminal(run.status)) return;
      workflow.checking = true;
      const input: GateInput = { run_id: run.run_id, worktree: session.worktreePath, baseline: session.baselineCommit, requirement: workflow.requirement, attempt: workflow.attempt, signal: workflow.controller.signal,
        remainingMs: () => workflow.budget.remainingMs() };
      try {
        await this.quality.execution(workflow.executionId, run.run_id, "implementation", workflow.attempt, "end", session.process.queueMs);
        workflow.budget.check();
        let diff: Awaited<ReturnType<Worktrees["inspectDiff"]>>;
        try { diff = await this.worktrees.inspectDiff(session.worktreePath, DEFAULT_DIFF_LIMITS); }
        catch (error) {
          if (!(error instanceof DiffLimitError) || workflow.attempt > (this.quality.maxRepairs ?? 0)) throw error;
          workflow.attempt++; workflow.executionId = randomUUID(); workflow.checking = false;
          this.notifyTrace(run.run_id, { type: "limit", kind: "diff_budget", code: "diff_limit_exceeded", action: "repair" });
          this.notifyTrace(run.run_id, { type: "repair", attempt: workflow.attempt, reason: "diff_limit" });
          this.setPhase(run, "repairing"); await this.persistState();
          await this.startExecution(session, run, workflow, renderPrompt("diff-limit-repair", { requirement: workflow.requirement, limit: error.message.slice(0, 200) })); return;
        }
        if (!diff.files.length && !diff.bytes) {
          // Nothing to verify or grade: the run ends with the writer's answer, reported as unverified rather than passed.
          if (!await this.releaseWriter(session, run)) return;
          // As assertUnchanged does for a verified candidate: nothing may appear once the writer is stopped.
          const after = await this.worktrees.inspectDiff(session.worktreePath, DEFAULT_DIFF_LIMITS);
          if (after.files.length || after.bytes) throw new HarnessError("candidate_changed", "candidate_changed_after_writer_finished");
          run.grader_findings = undefined;
          run.verification_status = NO_CHANGES_STATUS; run.grader_status = NO_CHANGES_STATUS;
          Object.assign(run.attempts!.at(-1)!, { verification_status: NO_CHANGES_STATUS, grader_status: NO_CHANGES_STATUS });
        } else {
          this.setPhase(run, "verifying"); await this.persistState();
          workflow.operation = this.quality.evaluate(input);
          const result = await workflow.operation; workflow.operation = undefined;
          if (workflow.controller.signal.aborted || isTerminal(run.status) || this.terminalClaims.has(run.run_id)) return;
          workflow.budget.check();
          run.grader_findings = result.grade?.findings;
          run.verification_status = result.verification.status; run.grader_status = result.grade?.status ?? "pending";
          Object.assign(run.attempts!.at(-1)!, { candidate_hash: result.candidate.hash, verification_status: run.verification_status, grader_status: run.grader_status, artifact: result.candidate.artifact,
            ...(result.candidate.fixes?.length ? { fixes: result.candidate.fixes } : {}), ...(result.candidate.fixer_cause ? { fixer_cause: result.candidate.fixer_cause } : {}),
            ...(result.timing ? { gate_timing: result.timing } : {}) });
          if (result.action === "repair") {
            workflow.attempt++; workflow.executionId = randomUUID(); workflow.checking = false;
            this.notifyTrace(run.run_id, { type: "repair", attempt: workflow.attempt, reason: repairReason(result) });
            this.setPhase(run, "repairing"); await this.persistState();
            await this.startExecution(session, run, workflow, result.repair_prompt!); return;
          }
          if (result.action === "fail") {
            if (result.failure?.code === "scope_violation") {
              await this.failRun(session, run, { code: "scope_violation", message: `Changes outside the allowed paths were not delivered: ${result.failure.files.slice(0, 10).join(", ")}` }); return;
            }
            if (result.grade?.cause) run.grader_cause = result.grade.cause;
            const cause = result.failure?.code === "verification_failed" ? result.failure.cause_code : undefined;
            await this.failRun(session, run, { code: "verification_failed", message: "Candidate retained as an isolated artifact; verification/grading did not pass", ...(cause ? { cause_code: cause } : {}) }); return;
          }
          // Writers are kept for reuse only under a trusted profile, so only runs with a workflow can hold one.
          if (!await this.releaseWriter(session, run)) return;
          const assertStarted = performance.now();
          try { await this.quality.assertUnchanged(result.candidate, input); }
          finally { const attempt = run.attempts!.at(-1)!; attempt.gate_timing = { ...attempt.gate_timing, assert_unchanged_ms: elapsedMs(assertStarted) }; }
        }
        workflow.controller.signal.throwIfAborted();
        this.setPhase(run, "finalizing"); await this.persistState();
      } catch (error) {
        workflow.operation = undefined;
        if (!isTerminal(run.status) && !this.terminalClaims.has(run.run_id)) {
          await this.failRun(session, run, classifyGateError(error));
        }
        return;
      }
    }
    if (this.deliveryApproval && !session.skipDelivery) {
      await this.requestDelivery(session, run);
      return;
    }
    // Claim synchronously after settle so cancellation cannot race finalization.
    if (!this.claimTerminal(run)) return;
    await this.finalizeClaimedRun(session, run);
  }

  /**
   * Stops a writer kept paused for a possible repair, before its change is checked one last time and
   * committed or offered for approval; false when it could not be stopped and the run was failed.
   */
  private async releaseWriter(session: SessionRecord, run: RunRecord): Promise<boolean> {
    try { await session.process.release?.(); return true; }
    catch {
      if (!isTerminal(run.status) && !this.terminalClaims.has(run.run_id)) {
        await this.failRun(session, run, { code: "container_stop_failed", message: "Changes were not delivered because the Agent container could not be confirmed stopped" });
      }
      return false;
    }
  }

  /** Commits the worktree for a run whose terminal claim the caller already holds. */
  private async finalizeClaimedRun(session: SessionRecord, run: RunRecord): Promise<void> {
    const workflow = this.workflows.get(run.run_id);
    try {
      let diff: Awaited<ReturnType<Worktrees["inspectDiff"]>>;
      try { diff = await this.worktrees.inspectDiff(session.worktreePath, DEFAULT_DIFF_LIMITS); }
      catch (error) {
        if (!(error instanceof DiffLimitError)) throw error;
        await this.failClaimedRun(session, run, classifyGateError(error));
        return;
      }
      this.notifyLifecycle(run.run_id, "commit", "start");
      const commit = await this.worktrees.commit(session.worktreePath, buildCommitMessage(run));
      this.notifyLifecycle(run.run_id, "commit", "end");
      session.baselineCommit = commit;
      run.changed_files = diff.files;
      run.diff_stat = diff.stat;
      // An empty diff commits nothing, so HEAD is not this run's commit and there is nothing to apply.
      if (diff.files.length || diff.bytes) {
        run.commit = commit;
        run.cherry_pick = `git cherry-pick ${commit}`;
      }
      this.pushEvent(run, { type: "diff", files: diff.files, stat: diff.stat, bytes: diff.bytes });
      this.updateRun(run, "completed");
      // A workflow delivery restored after a restart has no in-memory state, only its execution status.
      if (workflow || run.execution_status) { run.execution_status = "succeeded"; run.phase = "completed"; }
      this.finishActiveRun(session, run.run_id);
    } catch {
      this.notifyLifecycle(run.run_id, "commit", "end", true);
      run.error = { code: "commit_failed", message: "Changes remain in the isolated worktree and need attention" };
      this.updateRun(run, "failed");
      this.finishActiveRun(session, run.run_id);
    }
    await this.persistState();
  }

  /** Pauses a settled run until its owner approves the exact diff; an empty diff completes directly. */
  private async requestDelivery(session: SessionRecord, run: RunRecord): Promise<void> {
    if (isTerminal(run.status) || this.terminalClaims.has(run.run_id)) return;
    let diff: Awaited<ReturnType<Worktrees["inspectDiff"]>>;
    let digest: string;
    let patch: string;
    try {
      diff = await this.worktrees.inspectDiff(session.worktreePath, DEFAULT_DIFF_LIMITS);
      ({ digest, patch } = await this.deliveryCandidate(session, diff));
    } catch (error) {
      if (!isTerminal(run.status) && !this.terminalClaims.has(run.run_id)) await this.failRun(session, run, classifyGateError(error));
      return;
    }
    if (isTerminal(run.status) || this.terminalClaims.has(run.run_id)) return;
    if (!diff.files.length && !diff.bytes) {
      if (!this.claimTerminal(run)) return;
      await this.finalizeClaimedRun(session, run);
      return;
    }
    const ttlMs = this.deliveryApproval!.ttlMs;
    let approval: ReturnType<ApprovalStore["create"]>;
    try {
      // Persisted with its digest before the card exists, so a restart can still deliver exactly this diff.
      approval = this.approvals.create({ runId: run.run_id, toolCallId: "delivery", userId: run.owner_user_id, action: `Deliver ${diff.files.length} changed files` }, ttlMs, digest);
    } catch {
      await this.failRun(session, run, { code: "approval_persist_failed", message: "The delivery approval could not be saved; nothing was committed and the patch was kept" });
      return;
    }
    this.countApproval(run, approval.id, "requested");
    this.deliveries.set(run.run_id, { approvalId: approval.id, digest });
    this.workflows.get(run.run_id)?.budget.pause();
    const previous = this.deadlines.get(run.run_id);
    if (previous) clearTimeout(previous);
    const expiry = setTimeout(() => this.background(this.expireDelivery(session, run, approval.id)), ttlMs);
    expiry.unref();
    this.deadlines.set(run.run_id, expiry);
    run.phase = "awaiting_delivery";
    run.changed_files = diff.files;
    run.diff_stat = diff.stat;
    this.updateRun(run, "awaiting_approval");
    this.pushEvent(run, {
      type: "approval",
      kind: "delivery",
      approval_id: approval.id,
      title: `Deliver ${diff.files.length} changed file${diff.files.length === 1 ? "" : "s"}?`,
      detail: diff.stat,
      expires_at: new Date(approval.expiresAt).toISOString(),
      delivery: {
        files: diff.files,
        stat: diff.stat,
        verification_status: run.verification_status ?? "unverified",
        grader_status: run.grader_status ?? "not_run",
        excerpt: truncateUtf8(String(redact(patch, this.deliveryApproval!.secrets?.() ?? [])), DELIVERY_EXCERPT_BYTES),
        delivery_digest: digest,
      },
    });
    await this.persistState();
  }

  private async deliveryCandidate(session: SessionRecord, diff: Awaited<ReturnType<Worktrees["inspectDiff"]>>): Promise<{ digest: string; patch: string }> {
    const patch = await this.worktrees.patch!(session.worktreePath);
    const digest = createHash("sha256").update(JSON.stringify(diff.files)).update("\0").update(patch).digest("hex");
    return { digest: `sha256:${digest}`, patch };
  }

  private async decideDelivery(session: SessionRecord, run: RunRecord, approvalId: string, decision: "approve" | "reject"): Promise<void> {
    const pending = this.deliveries.get(run.run_id)!;
    if (!this.claimTerminal(run)) throw new RuntimeConflictError("Run is already finalizing");
    this.deliveries.delete(run.run_id);
    this.pushEvent(run, { type: "approval_decision", decision: decision === "approve" ? "approved" : "rejected", approval_id: approvalId });
    if (decision === "reject") {
      await this.failClaimedRun(session, run, { code: "delivery_rejected", message: "The owner discarded the changes; the patch was kept" });
      return;
    }
    let current: string;
    try {
      current = (await this.deliveryCandidate(session, await this.worktrees.inspectDiff(session.worktreePath, DEFAULT_DIFF_LIMITS))).digest;
    } catch (error) {
      await this.failClaimedRun(session, run, classifyGateError(error));
      return;
    }
    if (current !== pending.digest) {
      await this.failClaimedRun(session, run, { code: "delivery_candidate_changed", message: "The worktree changed after the delivery card was posted; nothing was committed" });
      return;
    }
    this.setPhase(run, "finalizing");
    await this.finalizeClaimedRun(session, run);
  }

  private countApproval(run: RunRecord, approvalId: string, outcome: "requested" | "approved" | "rejected" | "expired"): void {
    const counts = run.approvals ??= { requested: 0, approved: 0, rejected: 0, expired: 0, wait_ms: 0 };
    counts[outcome] += 1;
    if (outcome === "requested") { this.approvalOpened.set(approvalId, Date.now()); return; }
    const opened = this.approvalOpened.get(approvalId);
    this.approvalOpened.delete(approvalId);
    if (opened !== undefined) counts.wait_ms += Math.max(0, Date.now() - opened);
  }

  private async expireDelivery(session: SessionRecord, run: RunRecord, approvalId: string): Promise<void> {
    if (this.deliveries.get(run.run_id)?.approvalId !== approvalId || !this.claimTerminal(run)) return;
    this.deliveries.delete(run.run_id);
    this.countApproval(run, approvalId, "expired");
    await this.failClaimedRun(session, run, { code: "delivery_expired", message: "Nobody delivered the changes before the approval expired; the patch was kept" });
  }

  private async failRun(session: SessionRecord, run: RunRecord, failure: RunFailure): Promise<void> {
    if (!this.claimTerminal(run)) return;
    await this.failClaimedRun(session, run, failure);
  }

  private async failClaimedRun(session: SessionRecord, run: RunRecord, failure: RunFailure): Promise<void> {
    if (!await this.stopBeforeRollback(session, run)) {
      await this.persistState();
      return;
    }
    run.error = { ...failure };
    this.traceLimit(run.run_id, failure.code);
    this.updateRun(run, "failed");
    this.finishActiveRun(session, run.run_id);
    await this.safeRollback(session, run);
    await this.persistState();
  }

  private async timeoutRun(session: SessionRecord, run: RunRecord): Promise<void> {
    if (!this.claimTerminal(run)) return;
    if (!await this.stopBeforeRollback(session, run)) {
      await this.persistState();
      return;
    }
    run.error = { code: "run_timeout", message: "Agent prompt exceeded its deadline" };
    this.traceLimit(run.run_id, run.error.code);
    this.updateRun(run, "timed_out");
    this.finishActiveRun(session, run.run_id);
    await this.safeRollback(session, run);
    await this.persistState();
  }

  private async safeRollback(session: SessionRecord, run: RunRecord): Promise<void> {
    this.notifyLifecycle(run.run_id, "rollback", "start");
    try {
      await this.worktrees.rollback(session.worktreePath, session.baselineCommit);
      this.notifyLifecycle(run.run_id, "rollback", "end");
    } catch {
      this.notifyLifecycle(run.run_id, "rollback", "end", true);
      // Keep why the run failed; the rollback failure is a flag on it, not a replacement.
      run.error = run.error ? { ...run.error, rollback_failed: true } : { code: "rollback_failed", message: "Isolated worktree needs attention" };
    }
  }

  /** Stops every writer and keeps the undelivered change; false means the worktree must not be rolled back. */
  private async stopBeforeRollback(session: SessionRecord, run: RunRecord): Promise<boolean> {
    const workflow = this.workflows.get(run.run_id);
    try {
      workflow?.controller.abort();
      if (workflow?.discovery) await workflow.discovery.catch(() => {});
      if (workflow?.operation) await workflow.operation.catch(() => {});
      if (workflow?.checksOperation) await workflow.checksOperation.catch(() => {});
      await session.process.abort(workflow?.executionId ?? run.run_id);
      await this.quality?.stop?.(run.run_id);
    } catch {
      return this.refuseRollback(session, run, {
        code: "container_stop_failed",
        message: "Changes remain isolated because the Agent container could not be confirmed stopped",
      });
    }
    try {
      if (this.quality?.archive) await this.quality.archive({ run_id: run.run_id, worktree: session.worktreePath, baseline: session.baselineCommit, requirement: workflow?.requirement ?? "", attempt: workflow?.attempt ?? 0, signal: new AbortController().signal });
      await this.retainPatch(run, session.worktreePath, session.baselineCommit);
    } catch {
      return this.refuseRollback(session, run, {
        code: "archive_failed",
        message: "Changes remain in the isolated worktree because their patch could not be archived",
      });
    }
    return true;
  }

  private async retainPatch(run: RunRecord, worktree: string, baseline: string): Promise<void> {
    const archived = await this.archivePatch?.({ run_id: run.run_id, worktree, baseline });
    if (archived) run.patch_artifact = archived;
  }

  private refuseRollback(session: SessionRecord, run: RunRecord, failure: RunFailure): false {
    run.error = failure;
    this.updateRun(run, "failed");
    this.finishActiveRun(session, run.run_id);
    return false;
  }

  private finishActiveRun(session: SessionRecord, runId: string): void {
    const timer = this.deadlines.get(runId);
    if (timer) clearTimeout(timer);
    this.deadlines.delete(runId);
    this.stopDiskWatch(runId);
    if (this.workflows.has(runId)) this.quality?.close?.(runId);
    this.workflows.delete(runId);
    for (const key of this.mcpToolStarts.keys()) {
      if (key.startsWith(`${session.id}:`)) this.mcpToolStarts.delete(key);
    }
    if (session.activeRunId === runId) session.activeRunId = undefined;
  }

  private claimTerminal(run: RunRecord): boolean {
    if (isTerminal(run.status) || this.terminalClaims.has(run.run_id)) return false;
    this.terminalClaims.add(run.run_id);
    this.approvals.invalidateRun(run.run_id);
    const timer = this.deadlines.get(run.run_id);
    if (timer) clearTimeout(timer);
    this.deadlines.delete(run.run_id);
    this.stopDiskWatch(run.run_id);
    return true;
  }

  /** Moves a running run to its next phase and logs it, so followers of the event log see it without reading the run. */
  private setPhase(run: RunRecord, phase: string): void {
    if (run.phase === phase) return;
    run.phase = phase;
    this.pushEvent(run, { type: "phase", phase });
    this.notifyTrace(run.run_id, { type: "phase", phase });
  }

  private updateRun(run: RunRecord, status: RunStatus): void {
    run.status = status;
    if (run.execution_status && isTerminal(status)) {
      if (run.execution_status === "running") run.execution_status = status === "completed" ? "succeeded" : "failed";
      if (status !== "completed") run.phase = status;
      if (run.verification_status === "pending") run.verification_status = "unknown";
      if (run.grader_status === "pending") run.grader_status = "unknown";
    }
    run.updated_at = new Date().toISOString();
    this.pushEvent(run, { type: "status", status });
    // Recomputed in notifyRun once the final timing is known.
    if (isTerminal(status)) run.harness_metrics = computeHarnessMetrics(run);
  }

  private requireSession(sessionId: string): SessionRecord {
    const session = this.sessions.get(sessionId);
    if (!session || session.closed) throw new RuntimeNotFoundError("Session not found");
    return session;
  }

  async shutdown(): Promise<void> {
    for (const session of this.sessions.values()) {
      const run = session.activeRunId ? this.runs.get(session.activeRunId) : undefined;
      const state = run ? this.workflows.get(run.run_id) : undefined;
      if (run?.workflow_mode === 'structured' && state && this.quality?.canResume?.(run.run_id) && this.claimTerminal(run)) {
        try {
          state.controller.abort(); await state.discovery?.catch(() => {}); await this.quality.stopDiscovery?.(run.run_id);
          this.updateRun(run,'interrupted'); run.interrupted_at = new Date().toISOString();
          await this.persistState();
          const timer = this.deadlines.get(run.run_id); if (timer) clearTimeout(timer);
          this.deadlines.delete(run.run_id); this.workflows.delete(run.run_id); session.activeRunId = undefined;
          await this.persistState();
        } catch { run.error = { code: 'shutdown_stop_unconfirmed',message: 'Read-only workers could not be confirmed stopped; evidence retained' }; this.updateRun(run,'failed'); await this.persistState(); }
      } else if (session.activeRunId && !this.deliveries.has(session.activeRunId)) { try { await this.cancel(session.activeRunId, session.ownerUserId); } catch { /* retain worktree if stop fails */ } }
      else if (session.activeRunId) {
        // A pending delivery outlives the process: its approval is in the ledger and the next start re-arms the expiry.
        const timer = this.deadlines.get(session.activeRunId); if (timer) clearTimeout(timer);
        this.deadlines.delete(session.activeRunId);
      }
      try { await session.process.close(); } catch { /* stop failure already audited */ }
    }
  }

  private notifyLifecycle(runId: string, name: string, phase: "start" | "end", failed = false, sessionId?: string): void {
    try { this.observeLifecycle?.(runId, name, phase, failed, sessionId); } catch { /* monitoring must not fail work */ }
  }

  private notifyTrace(runId: string, signal: TraceSignal): void {
    try { this.observeTrace?.(runId, signal); } catch { /* monitoring must not fail work */ }
  }

  /** A run that failed because it hit one of the harness's limits says which, on its trace. */
  private traceLimit(runId: string, code: string): void {
    const kind = LIMIT_KINDS[code];
    if (kind) this.notifyTrace(runId, { type: "limit", kind, code, action: "fail" });
  }

  private notifyRun(run: RunRecord): void {
    try {
      run.traceparent ??= this.captureTraceContext?.(run.run_id);
      if (run.workflow_mode === 'structured') {
        const nodes = this.quality?.tasks?.(run.run_id) ?? [];
        run.workflow_summary = { revision: Math.max(0,...nodes.map(node => node.wave)), total: nodes.length, completed: nodes.filter(node => node.state === 'succeeded').length, unresolved: nodes.filter(node => node.state === 'unresolved').length, agent_work_ms: nodes.reduce((sum,node) => sum + (node.agent_work_ms ?? node.duration_ms ?? 0),0), queue_ms: nodes.reduce((sum,node) => sum + (node.queue_ms ?? 0),0) };
      }
      const workflow = this.workflows.get(run.run_id);
      if (workflow) {
        run.budget = workflow.budget.snapshot();
        const wall = Date.now() - Date.parse(run.created_at);
        // Reproduction consumes the shared budget but predates this execution's wall clock.
        const active = workflow.budget.activeMs() + workflow.initialActiveMs - workflow.priorActiveMs;
        run.timing = { wall_ms: wall, active_ms: active, human_wait_ms: Math.max(0, wall - active - (run.suspended_ms ?? 0)) };
      }
      if (!["running", "awaiting_approval"].includes(run.status) && run.capture_complete === undefined) {
        const capture = this.captureState?.(run.run_id);
        run.capture_complete = capture?.complete ?? null;
        run.capture_reasons = capture?.reasons ?? [];
      }
      if (isTerminal(run.status)) run.harness_metrics = computeHarnessMetrics(run);
      this.observeRun?.(structuredClone(run)); } catch { /* monitoring cannot fail agent runs */ }
  }

  /** Event handlers cannot await persistence; a failure must fail closed rather than become an unhandled rejection. */
  private persistInBackground(): void {
    this.background(this.persistState());
  }

  /** Fire-and-forget control work: persistence failures mark the runtime unhealthy instead of crashing Node. */
  private background(work: Promise<unknown>): void {
    work.catch((error: unknown) => {
      if (this.stateStore) this.stateStore.healthy = false;
      console.error("Agent runtime control state could not be persisted; runtime marked unhealthy", error instanceof Error ? error.message : error);
    });
  }

  /** Observational updates (tokens, tools, turns, usage) coalesce into at most one write per second. */
  private persistSoon(): void {
    if (this.persistTimer) return;
    this.persistTimer = setTimeout(() => { this.persistTimer = undefined; this.persistInBackground(); }, 1_000);
    this.persistTimer.unref?.();
  }

  private async persistState(): Promise<void> {
    if (this.persistTimer) { clearTimeout(this.persistTimer); this.persistTimer = undefined; }
    for (const run of this.runs.values()) {
      if (isTerminal(run.status) && this.observedFinal.has(run.run_id) && this.observedFinal.get(run.run_id) === run.updated_at) continue;
      this.notifyRun(run);
      if (isTerminal(run.status)) { this.observedFinal.set(run.run_id, run.updated_at); this.streamingAnswers.delete(run.run_id); }
      else this.observedFinal.delete(run.run_id);
    }
    this.pruneRuns();
    if (!this.stateStore) return;
    try { await this.stateStore.save({
      schema_version: 1,
      sessions: [...this.sessions.values()].map((session) => ({
        id: session.id,
        key: session.key,
        ownerUserId: session.ownerUserId,
        modelRef: session.modelRef,
        autoRouting: session.autoRouting,
        worktreePath: session.worktreePath,
        ...(session.gitDir ? { gitDir: session.gitDir } : {}),
        branch: session.branch,
        baselineCommit: session.baselineCommit,
        activeRunId: session.activeRunId,
        ...(session.skipDelivery ? { skipDelivery: true } : {}),
        ...(session.sealRequired ? { sealRequired: true } : {}),
        closed: session.closed,
        lastActivity: session.lastActivity,
      })),
      runs: [...this.runs.values()].map((run) => structuredClone(run)),
    });
    } catch (error) {
      // Retain isolated changes and stop all work if execution state cannot be durable.
      for (const workflow of this.workflows.values()) workflow.controller.abort();
      await Promise.allSettled([...this.sessions.values()].filter(session => session.activeRunId).map(async session => {
        const runId = session.activeRunId!;
        await session.process.abort(this.workflows.get(runId)?.executionId ?? runId);
        await this.quality?.stop?.(runId);
      }));
      throw error;
    }
  }
}

/** Classify a quality-gate exception so users see what actually blocked delivery. */
/** Trailers let reviewers trace a delivered commit back to its run and how (or whether) it was verified. */
export function buildCommitMessage(run: RunRecord): string {
  const trailers = [`Pi-Run-Id: ${run.run_id}`, `Pi-Model: ${run.provider}/${run.model}`, `Pi-Verification: ${run.verification_status ?? "unverified"}`];
  if (run.grader_status) trailers.push(`Pi-Grader: ${run.grader_status}`);
  const summary = run.task_summary ? boundSubject(run.task_summary) : undefined;
  return `${COMMIT_SUBJECT_PREFIX}${summary || run.run_id}\n\n${trailers.join("\n")}`;
}

const COMMIT_SUBJECT_PREFIX = "Pi agent: ";
const COMMIT_SUBJECT_MAX = 72;

/** One redacted line that fits the commit subject after its prefix; undefined when nothing is left. */
export function summarizeTask(text: string): string | undefined {
  // Redact before joining lines: a credential assignment masks the rest of its own line only.
  return boundSubject(String(redact(text)));
}

function boundSubject(text: string): string | undefined {
  const line = text.replace(/[\s\p{Cc}]+/gu, " ").trim();
  if (!line) return undefined;
  const max = COMMIT_SUBJECT_MAX - COMMIT_SUBJECT_PREFIX.length;
  const chars = Array.from(line);
  return chars.length <= max ? line : `${chars.slice(0, max - 1).join("").trimEnd()}…`;
}

/** Failure codes that mean the run hit a harness limit, by the limit's kind. */
const LIMIT_KINDS: Record<string, string> = {
  workflow_budget_exhausted: "budget",
  diff_limit_exceeded: "diff_budget",
  disk_quota_exceeded: "disk_quota",
  session_quota_exceeded: "session_quota",
  agent_turn_limit: "turns",
  agent_tool_limit: "tool_calls",
  agent_output_truncated: "output_tokens",
  run_timeout: "deadline",
};

/** Why the gate sent a candidate back: out-of-scope edits, failed checks, or a grader asking for changes. */
function repairReason(result: GateResult): string {
  if (result.failure?.code === "scope_violation") return "scope_violation";
  return result.verification.status === "passed" ? "grader_needs_changes" : "verification_failed";
}

/** Non-completed executions are never delivered; each outcome gets its own actionable code. */
function settleFailure(event: Extract<PublicRunEvent, { type: "settled" }>): RunFailure {
  if (event.outcome === "limit_reached") {
    return event.limit === "turns"
      ? { code: "agent_turn_limit", message: "Agent stopped at its turn limit before finishing; changes were not delivered" }
      : { code: "agent_tool_limit", message: "Agent stopped at its tool-call limit before finishing; changes were not delivered" };
  }
  if (event.outcome === "truncated") return { code: "agent_output_truncated", message: "Model output hit its token limit; changes were not delivered" };
  if (event.outcome === "aborted") return { code: "agent_aborted", message: "Agent execution was aborted before finishing; changes were not delivered" };
  return { code: "provider_error", message: event.error_message ? `Model provider error: ${event.error_message}` : "Model provider returned an error; changes were not delivered" };
}

function validateTaskId(value: unknown): void {
  if (value !== undefined && (typeof value !== "string" || !value.trim() || value.length > 128)) throw new RuntimeError("Invalid task_id", "invalid_request", 400);
}

function validateSessionInput(input: SessionInput): void {
  validateTaskId(input.task_id);
  for (const field of [input.team_id, input.channel_id, input.thread_ts, input.user_id, input.prompt]) {
    if (typeof field !== "string" || !field.trim()) throw new RuntimeError("Required session field is missing", "invalid_request", 400);
  }
  if (input.prompt.length > 20_000) throw new RuntimeError("Prompt is too large", "invalid_request", 400);
  if (input.routing_text !== undefined && typeof input.routing_text !== "string") {
    throw new RuntimeError("routing_text must be a string", "invalid_request", 400);
  }
}

function resumeFromPatchPrompt(run: RunRecord): string {
  const outcome = run.error ? `${run.status} (${run.error.code}: ${run.error.message})` : run.status;
  return [
    `Continue from the previous attempt's patch (run ${run.run_id}).`,
    "That attempt's retained, redacted patch is already applied to this worktree as uncommitted changes; review it before building on it.",
    `The previous attempt ended ${outcome}.`,
    `Task: ${run.workflow_requirement ?? run.task_summary ?? "the previous attempt's task"}`,
    "Finish the task from these changes and fix what made the previous attempt fail.",
  ].join("\n");
}

/** Whole milliseconds since a performance.now() reading. */
function elapsedMs(started: number): number {
  return Math.max(0, Math.round(performance.now() - started));
}

function isTerminal(status: RunStatus): boolean {
  return ["completed", "rejected", "cancelled", "failed", "timed_out", "interrupted"].includes(status);
}

export interface DeliveryApprovalOptions {
  /** How long the owner has to deliver before the changes are discarded (patch kept). */
  ttlMs: number;
  /** Extra secret values to mask in the diff excerpt shown on the delivery card. */
  secrets?: () => string[];
}

const DELIVERY_EXCERPT_BYTES = 1_800;

function truncateUtf8(text: string, maxBytes: number): string {
  if (Buffer.byteLength(text) <= maxBytes) return text;
  const marker = "\n… (truncated)";
  let cut = Buffer.from(text).subarray(0, maxBytes - Buffer.byteLength(marker)).toString("utf8");
  // A split multi-byte character decodes to U+FFFD; drop it.
  cut = cut.replace(/\uFFFD$/, "");
  return `${cut}${marker}`;
}
