import { BudgetRpcClient, budgetRefusal, deriveBudgetRpcSecret, type BudgetAdmissionLedger, type BudgetRefusal } from "./budget-rpc.js";
import { BudgetLedger } from "./budget-ledger.js";
import { admitBudget, type ModelPrice } from "./gateway-budget.js";
import { allowedAnthropicBeta, sanitizeAgentRequest } from "./gateway-request-policy.js";
import { OUTPUT_TOKEN_CEILING } from "./run-budget.js";
import { createServer, type IncomingMessage, type ServerResponse, type Server } from "node:http";
import { guardedHandler } from "./http-handler.js";
import { pipeline } from "node:stream/promises";
import { SpanStatusCode, type Span } from "@opentelemetry/api";
import { AgentTracing } from "./tracing.js";
import { Readable } from "node:stream";
import { pathToFileURL } from "node:url";

import {
  JEV_CLASSIFIER_MODEL,
  listAgentModels,
  resolveAgentModel,
  type AgentModelSpec,
  type AgentProvider,
  type AgentReasoningEffort,
} from "./agent-model.js";
import { verifyClassifierGatewayToken, verifyGatewayToken } from "./gateway-token.js";

const MAX_BODY_BYTES = 2 * 1024 * 1024;
/** Pi issues one request at a time; extra parallel streams on one token indicate a process bypassing Pi. */
const MAX_STREAMS_PER_TOKEN = 4;
/** Far above any configured turn and tool limit; only a looping or abused token reaches it. */
const MAX_REQUESTS_PER_TOKEN = 500;

export type ProviderApiKeys = Partial<Record<AgentProvider | "openrouter", string>>;
/** Why the gateway answered 429, beside the `code` clients already match; only a budget refusal varies, with what the budget said. */
export type RefusalCause = BudgetRefusal | "too_many_streams" | "request_cap";

export function createModelGateway(options: {
  budgetLedger?: BudgetAdmissionLedger;
  /** Model requests one run token may make in its lifetime; a safety net against a looping agent. */
  maxRequestsPerToken?: number;
  prices?: Record<string, ModelPrice>;
  signingSecret: string;
  providerApiKeys: ProviderApiKeys;
  fetchFn?: typeof fetch;
  classifierTimeoutMs?: number;
  tracing?: AgentTracing;
}) {
  const fetchFn = options.fetchFn ?? fetch;
  const classifierCalls = new Map<string, { count: number; expiresAt: number }>();
  const activeStreams = new Map<string, number>();
  const requestCounts = new Map<string, { count: number; expiresAt: number }>();
  // Executions whose prompt time the budget store has already handed over; it never gives one twice, so stop asking.
  const firstModelKnown = new Map<string, number>();
  const firstModel = async (execution: string, expiresAt: number): Promise<number | undefined> => {
    const now = Date.now();
    for (const [id, expires] of firstModelKnown) if (expires < now) firstModelKnown.delete(id);
    if (firstModelKnown.has(execution)) return undefined;
    const sent = await Promise.resolve(options.budgetLedger?.firstModel(execution)).catch(() => undefined);
    // No answer can mean the prompt is not recorded yet; the next request asks again.
    if (sent !== undefined) firstModelKnown.set(execution, expiresAt);
    return sent;
  };
  return createServer(guardedHandler("model-gateway", async (request, response) => {
    if (request.method === "GET" && request.url === "/health") {
      sendJson(response, 200, {
        status: "healthy",
        providers: listAgentModels().map((model) => ({
          provider: model.provider,
          model: model.id,
          configured: Boolean(options.providerApiKeys[model.provider]),
        })),
      });
      return;
    }
    if (request.method !== "POST") {
      sendJson(response, 404, { error: { code: "not_found", message: "Endpoint not found" } });
      return;
    }
    const token = extractToken(request);
    if (request.url === JEV_CLASSIFIER_MODEL.gatewayPath) {
      const claims = verifyClassifierGatewayToken(token, options.signingSecret);
      if (!claims) {
        sendJson(response, 401, { error: { code: "invalid_gateway_token", message: "Invalid gateway token" } });
        return;
      }
      const providerApiKey = options.providerApiKeys.openrouter;
      if (!providerApiKey) {
        sendJson(response, 503, { error: { code: "provider_not_configured", message: "Requested model provider is not configured" } });
        return;
      }
      let rawBody: Buffer;
      try {
        rawBody = await readBody(request);
        if (rawBody.length > 128 * 1024 || !validateClassifierModelRequest(JSON.parse(rawBody.toString("utf8")))) {
          throw new Error("invalid classifier request");
        }
      } catch {
        sendJson(response, 400, {
          error: { code: "invalid_request", message: "Request does not match the token-bound classifier configuration" },
        });
        return;
      }
      const now = Date.now();
      for (const [runId, entry] of classifierCalls) {
        if (entry.expiresAt < now) classifierCalls.delete(runId);
      }
      // Workflow-bound tokens are refused by budget admission once the run ends; the rest ask whether their run is still active.
      if (!claims.workflowRunId && options.budgetLedger?.active) {
        let active: boolean;
        try { active = await options.budgetLedger.active(claims.runId); }
        catch { sendJson(response, 503, { error: { code: "revocation_unavailable", message: "Whether this run is still active could not be confirmed" } }); return; }
        // A workflow-bound token of an ended run is refused as an exhausted budget; this one is no different.
        if (!active) { refuse(response, options.tracing, claims, "token_revoked", "This run has ended; its classifier token is revoked", "exhausted"); return; }
      }
      const budget = classifierCalls.get(claims.runId) ?? { count: 0, expiresAt: claims.expiresAt };
      if (budget.count >= claims.maxCalls) {
        refuse(response, options.tracing, claims, "classifier_call_budget_exhausted", "Classifier call budget exhausted", "request_cap");
        return;
      }
      classifierCalls.set(claims.runId, { count: budget.count + 1, expiresAt: claims.expiresAt });
      let admission: { body: Buffer; data: (chunk: Buffer) => void; finish: () => unknown };
      // Classifier tokens are bounded by maxCalls; only workflow-bound ones are also metered.
      if (!claims.workflowRunId) admission = { body: rawBody, data: () => {}, finish: () => {} };
      else try { admission = await admitBudget(options.budgetLedger, options.prices ?? {}, claims.workflowRunId, `${claims.provider}/${claims.model}`, rawBody, claims.runId); rawBody = admission.body; }
      catch (error) { refuse(response, options.tracing, claims, "workflow_budget_unavailable_or_exhausted", "Model budget unavailable or exhausted", budgetRefusal(error)); return; }
      const requestStarted = performance.now();
      const sent = await firstModel(claims.runId, claims.expiresAt);
    if (sent !== undefined) options.tracing?.firstModel(claims.runId, claims.traceparent, sent);
    const span = options.tracing?.gateway(claims.runId, claims.traceparent, claims.provider, claims.model);
      const disconnect = upstreamDisconnect(response, span);
      try {
        const upstream = await fetchFn(JEV_CLASSIFIER_MODEL.upstreamUrl, {
          method: "POST",
          headers: {
            authorization: `Bearer ${providerApiKey}`,
            "content-type": "application/json",
            "x-pi-run-id": claims.runId,
          },
          body: rawBody.toString("utf8"),
          signal: AbortSignal.any([disconnect.signal, AbortSignal.timeout(options.classifierTimeoutMs ?? 5_000)]),
        });
        const headers: Record<string, string> = { "cache-control": "no-store" };
        for (const name of ["content-type", "request-id", "x-request-id"]) {
          const value = upstream.headers.get(name);
          if (value) headers[name] = value;
        }
        response.writeHead(upstream.status, headers);
        await forwardUpstream(upstream, response, span, requestStarted, admission.data);
      } catch {
        span?.setStatus({code: SpanStatusCode.ERROR});
        if (!response.headersSent) sendJson(response, 502, { error: { code: "upstream_unavailable", message: "Model provider unavailable" } });
        else response.destroy();
      } finally { await admission.finish(); disconnect.close(); span?.end(); }
      return;
    }
    const claims = verifyGatewayToken(token, options.signingSecret);
    if (!claims) {
      sendJson(response, 401, { error: { code: "invalid_gateway_token", message: "Invalid gateway token" } });
      return;
    }
    const model = resolveAgentModel(`${claims.provider}/${claims.model}`);
    // SDKs may append query strings (Anthropic beta client posts to /v1/messages?beta=true).
    if (requestPath(request.url) !== model.gatewayPath) {
      sendJson(response, 403, { error: { code: "provider_path_mismatch", message: "Gateway token cannot use this provider path" } });
      return;
    }
    const providerApiKey = options.providerApiKeys[model.provider];
    if (!providerApiKey) {
      sendJson(response, 503, { error: { code: "provider_not_configured", message: "Requested model provider is not configured" } });
      return;
    }
    // Parsed once here and encoded once below, by budget admission when there is a budget store.
    let sanitized: Record<string, unknown>;
    try {
      const body = JSON.parse((await readBody(request)).toString("utf8"));
      if (!validateAgentModelRequest(body, model, claims.reasoningEffort)) throw new Error("invalid model request");
      const policy = sanitizeAgentRequest(model.api, body);
      if (!policy.ok) {
        sendJson(response, 400, { error: { code: "request_field_not_allowed", message: `Request field is not allowed through the gateway: ${policy.field}` } });
        return;
      }
      sanitized = policy.body;
    } catch {
      sendJson(response, 400, {
        error: { code: "invalid_request", message: "Request does not match the token-bound model configuration" },
      });
      return;
    }
    const now = Date.now();
    for (const [runId, entry] of requestCounts) if (entry.expiresAt < now) requestCounts.delete(runId);
    const requests = requestCounts.get(claims.runId) ?? { count: 0, expiresAt: claims.expiresAt };
    if (requests.count >= (options.maxRequestsPerToken ?? MAX_REQUESTS_PER_TOKEN)) {
      refuse(response, options.tracing, claims, "too_many_requests", "This run has made too many model requests", "request_cap");
      return;
    }
    requestCounts.set(claims.runId, { count: requests.count + 1, expiresAt: claims.expiresAt });
    const active = activeStreams.get(claims.runId) ?? 0;
    if (active >= MAX_STREAMS_PER_TOKEN) {
      refuse(response, options.tracing, claims, "too_many_streams", "Too many concurrent model requests for this run", "too_many_streams");
      return;
    }
    // Claim the slot before any await: checking, awaiting budget admission, then incrementing let
    // concurrent requests on one token all observe the same count and exceed the cap.
    activeStreams.set(claims.runId, active + 1);
    const releaseSlot = () => {
      const remaining = (activeStreams.get(claims.runId) ?? 1) - 1;
      if (remaining > 0) activeStreams.set(claims.runId, remaining); else activeStreams.delete(claims.runId);
    };
    let admission: { body: Buffer; data: (chunk: Buffer) => void; finish: () => Promise<{ truncated: boolean }> | void };
    // Tests and local tools may run without a budget store; the gateway process itself refuses to start without one.
    if (!options.budgetLedger) admission = { body: Buffer.from(JSON.stringify(sanitized)), data: () => {}, finish: () => {} };
    else {
      try { admission = await admitBudget(options.budgetLedger, options.prices ?? {}, claims.workflowRunId, `${claims.provider}/${claims.model}`, sanitized, claims.runId, claims.outputTokenLimit === undefined ? undefined : Math.min(OUTPUT_TOKEN_CEILING, claims.outputTokenLimit)); }
      catch (error) { releaseSlot(); refuse(response, options.tracing, claims, "workflow_budget_unavailable_or_exhausted", "Model budget unavailable or exhausted", budgetRefusal(error)); return; }
    }
    const rawBody = admission.body;
    const requestStarted = performance.now();
    const sent = await firstModel(claims.runId, claims.expiresAt);
    if (sent !== undefined) options.tracing?.firstModel(claims.runId, claims.traceparent, sent);
    const span = options.tracing?.gateway(claims.runId, claims.traceparent, claims.provider, claims.model);
    const disconnect = upstreamDisconnect(response, span);
    try {
      const upstream = await fetchFn(model.upstreamUrl, {
        method: "POST",
        headers: upstreamHeaders(request, model, providerApiKey, claims.runId),
        body: rawBody.toString("utf8"),
        signal: AbortSignal.any([disconnect.signal, AbortSignal.timeout(16 * 60_000)]),
      });
      const headers: Record<string, string> = { "cache-control": "no-store" };
      for (const name of ["content-type", "openai-request-id", "request-id", "x-request-id"]) {
        const value = upstream.headers.get(name);
        if (value) headers[name] = value;
      }
      response.writeHead(upstream.status, headers);
      await forwardUpstream(upstream, response, span, requestStarted, admission.data);
    } catch {
      span?.setStatus({code: SpanStatusCode.ERROR});
      if (!response.headersSent) sendJson(response, 502, { error: { code: "upstream_unavailable", message: "Model provider unavailable" } });
      else response.destroy();
    } finally {
      releaseSlot();
      const finished = await admission.finish();
      if (finished?.truncated) {
        span?.setAttribute("gen_ai.response.truncated", true);
        // Measured, not acted on: the host counts it on the run; a host that cannot be told loses only the count.
        await Promise.resolve(options.budgetLedger?.truncated?.(claims.runId, claims.role)).catch(() => undefined);
      }
      disconnect.close(); span?.end();
    }
  }));
}

export function upstreamDisconnect(response: ServerResponse, span?: Span): {signal: AbortSignal; close: () => void} {
  const controller = new AbortController();
  const closed = () => { if (!response.writableFinished) {span?.setStatus({code:SpanStatusCode.ERROR});span?.setAttribute("http.client_disconnected",true);span?.end();controller.abort();} };
  response.once("close",closed);
  if(response.destroyed) closed();
  return {signal:controller.signal,close:()=>response.off("close",closed)};
}

export function closeModelGateway(server: Server, tracing?: Pick<AgentTracing, "close">, graceMs = 1000): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => server.closeAllConnections(), graceMs);
    server.close(() => {
      clearTimeout(timer);
      Promise.resolve(tracing?.close()).then(resolve, reject);
    });
  });
}

async function forwardUpstream(upstream: Response, response: ServerResponse, span?: Span, requestStarted = performance.now(), data?: (chunk: Buffer) => void): Promise<void> {
  span?.setAttribute("http.response.status_code",upstream.status);
  if(upstream.status>=400) span?.setStatus({code:SpanStatusCode.ERROR});
  for(const name of ["request-id","x-request-id","openai-request-id"]) {const id=upstream.headers.get(name); if(id)span?.setAttribute("gen_ai.response.request_id",id);}
  if(!upstream.body){response.end();return;}
  const stream=Readable.fromWeb(upstream.body as never); let first=true;
  stream.on("data",(chunk: Buffer)=>{data?.(chunk);if(first){first=false;span?.setAttribute("http.first_stream_data_ms", performance.now()-requestStarted);span?.addEvent("stream.first_data");}});
  await pipeline(stream,response);
}

export function validateAgentModelRequest(body: unknown, model: AgentModelSpec, effort: AgentReasoningEffort = model.reasoningEffort): boolean {
  if (!isRecord(body) || body.model !== model.id) return false;
  if (model.api === "openai-responses") {
    return isRecord(body.reasoning) && body.reasoning.effort === effort;
  }
  if (model.api === "anthropic-messages") {
    if (!isRecord(body.output_config)) return false;
    if (model.compat?.supportsMidConvoEffort !== true) return body.output_config.effort === effort;
    // Pi fixes the top-level effort at "high" for these models and sets the turn's effort in a final system message.
    const last: unknown = Array.isArray(body.messages) ? body.messages.at(-1) : undefined;
    return body.output_config.effort === "high" && isRecord(last) && last.role === "system"
      && Array.isArray(last.content) && last.content.length === 0
      && isRecord(last.output_config) && last.output_config.effort === effort;
  }
  return isRecord(body.thinking)
    && body.thinking.type === "enabled"
    && body.reasoning_effort === effort;
}

export function validateClassifierModelRequest(body: unknown): boolean {
  if (!isRecord(body) || body.model !== JEV_CLASSIFIER_MODEL.id || !isRecord(body.state) || !isRecord(body.questions)) {
    return false;
  }
  const questions = Object.entries(body.questions);
  if (questions.length < 1 || questions.length > 16) return false;
  return questions.every(([id, value]) => {
    if (!id || id.length > 100 || !isRecord(value) || !boundedText(value.instructions, 2_000)) return false;
    if (value.type === "choice") {
      if (!isRecord(value.criteria)) return false;
      const criteria = Object.entries(value.criteria);
      return criteria.length >= 2 && criteria.length <= 32
        && criteria.every(([label, description]) => Boolean(label) && label.length <= 100 && boundedText(description, 2_000));
    }
    if (value.type === "score") {
      return Array.isArray(value.criteria) && value.criteria.length >= 2 && value.criteria.length <= 16
        && value.criteria.every((description) => boundedText(description, 2_000));
    }
    if (value.type === "noul") {
      return isRecord(value.criteria)
        && boundedText(value.criteria.true, 2_000)
        && boundedText(value.criteria.false, 2_000);
    }
    return false;
  });
}

function boundedText(value: unknown, maxLength: number): value is string {
  return typeof value === "string" && value.trim().length > 0 && value.length <= maxLength;
}

function extractToken(request: IncomingMessage): string {
  const authorization = request.headers.authorization ?? "";
  if (authorization.startsWith("Bearer ")) return authorization.slice(7);
  const apiKey = request.headers["x-api-key"];
  return typeof apiKey === "string" ? apiKey : "";
}

function upstreamHeaders(
  request: IncomingMessage,
  model: AgentModelSpec,
  apiKey: string,
  runId: string,
): Record<string, string> {
  const headers: Record<string, string> = {
    "content-type": "application/json",
    "x-pi-run-id": runId,
  };
  for (const name of ["accept", "anthropic-version"]) {
    const value = request.headers[name];
    if (typeof value === "string") headers[name] = value;
  }
  const beta = allowedAnthropicBeta(typeof request.headers["anthropic-beta"] === "string" ? request.headers["anthropic-beta"] : undefined);
  if (beta) headers["anthropic-beta"] = beta;
  if (model.provider === "anthropic") headers["x-api-key"] = apiKey;
  else headers.authorization = `Bearer ${apiKey}`;
  return headers;
}

function requestPath(url: string | undefined): string {
  try { return new URL(url ?? "", "http://gateway.invalid").pathname; } catch { return ""; }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

async function readBody(request: IncomingMessage): Promise<Buffer> {
  const chunks: Buffer[] = [];
  let total = 0;
  for await (const chunk of request) {
    const buffer = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    total += buffer.length;
    if (total > MAX_BODY_BYTES) throw new Error("request too large");
    chunks.push(buffer);
  }
  return Buffer.concat(chunks);
}

function sendJson(response: ServerResponse, status: number, payload: unknown): void {
  response.writeHead(status, { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" });
  response.end(JSON.stringify(payload));
}

/** A refused request never reaches a provider, so its request span is opened and closed here with the reason. */
function refuse(response: ServerResponse, tracing: AgentTracing | undefined, claims: { runId: string; traceparent?: string; provider: string; model: string }, code: string, message: string, cause: RefusalCause): void {
  const span = tracing?.gateway(claims.runId, claims.traceparent, claims.provider, claims.model);
  span?.setAttributes({ "http.response.status_code": 429, "agent.error.code": code, "agent.error.cause_code": cause });
  span?.setStatus({ code: SpanStatusCode.ERROR });
  span?.end();
  sendJson(response, 429, { error: { code, message, cause } });
}

/** Every agent request must be metered; a gateway without a budget store would pass requests through unbounded. */
export function gatewayLedgerFromEnv(env: NodeJS.ProcessEnv, secret: string): BudgetAdmissionLedger {
  if (env.PI_AGENT_BUDGET_RPC_URL) return new BudgetRpcClient(env.PI_AGENT_BUDGET_RPC_URL, deriveBudgetRpcSecret(secret));
  if (env.PI_AGENT_BUDGET_FILE) return new BudgetLedger(env.PI_AGENT_BUDGET_FILE);
  throw new Error("PI_AGENT_BUDGET_RPC_URL (or PI_AGENT_BUDGET_FILE) is required so every model request is metered");
}

const entrypoint = process.argv[1] ? pathToFileURL(process.argv[1]).href : undefined;
if (entrypoint === import.meta.url) {
  const signingSecret = process.env.MODEL_GATEWAY_SIGNING_SECRET ?? "";
  const providerApiKeys: ProviderApiKeys = {
    openai: process.env.OPENAI_API_KEY,
    anthropic: process.env.ANTHROPIC_API_KEY,
    "opencode-go": process.env.OPENCODE_API_KEY,
    openrouter: process.env.OPENROUTER_API_KEY,
  };
  if (!signingSecret || !Object.values(providerApiKeys).some(Boolean)) {
    throw new Error("MODEL_GATEWAY_SIGNING_SECRET and at least one provider API key are required");
  }
  const tracing = AgentTracing.fromEnvironment("pi-model-gateway");
  const ledger = gatewayLedgerFromEnv(process.env, signingSecret);
  const prices = JSON.parse(process.env.PI_AGENT_MODEL_PRICES_JSON ?? "{}");
  const server = createModelGateway({ signingSecret, providerApiKeys, tracing, budgetLedger: ledger, prices });
  server.on("close", () => { if (ledger instanceof BudgetLedger) ledger.close(); });
  server.listen(8080, "0.0.0.0");
  let closing = false;
  for (const signal of ["SIGTERM", "SIGINT"] as const) process.once(signal, () => {
    if (closing) return;
    closing = true;
    void closeModelGateway(server, tracing).catch(() => {
      console.error(JSON.stringify({event: "agent_otel_shutdown_failed", service: "pi-model-gateway"}));
    });
  });
}
