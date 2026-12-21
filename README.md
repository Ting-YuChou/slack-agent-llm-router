# Slack Agent LLM Router

A Slack bot that routes chat across multiple LLMs and runs sandboxed coding agents. Each agent task gets an isolated git worktree and a locked-down container, passes automated checks and an AI grader, and is committed only after you approve the diff.

## What It Does

### Coding agent

- Start a task from Slack with `/llm agent <task>`, the "Run Pi Agent" message shortcut, or a reply in the agent's thread; each thread is one stateful Pi 1.8.0 session
- Runs every task in its own git worktree and a container with a read-only root filesystem, no capabilities and no internet; model and MCP calls go through gateways that hold the real credentials and enforce per-run budgets
- Checks each change with the profile's checks against both the candidate and the trusted baseline tests, then an AI grader that must cite file and line evidence; failures go back to the writer for up to two repairs
- Commits only after you approve the exact diff in Slack, and never pushes: you get a `git cherry-pick` command, and a failed run keeps its patch so you can download it or resume from it
- Picks the model and effort per task with Jev routing, and offers trusted read-only MCP access (GitHub, ClickHouse, Context7, CodeGraph) through Codemode
- Supports opt-in [structured multi-agent investigation](docs/agent-structured-workflow.md) before a single verified writer, with bounded parallelism, shared budgets and read-only-stage resume
- Can propose a fix when an allowlisted CI workflow fails on a PR, and publish it as a Draft PR once you approve

### LLM router

- Routes requests across `gpt-5`, `claude-sonnet-5-5`, and optional local `vLLM` models
- Exposes a protected API for query routing and dashboard access
- Supports Slack bot interactions through `app_mention`, slash commands, and active reply threads
- Can enrich current-info answers with Tavily-backed `web_search` results and structured sources
- Persists analytics and request events through Kafka and ClickHouse when the pipeline is enabled
- Supports Redis-backed cache and Slack state for multi-process durability

## Current Routing Behavior

The default host-run config in [config/config.yaml](config/config.yaml) is tuned like this:

- `gpt-5` is the default model
- `claude-sonnet-5-5` gets extra weight for `enterprise` users and difficult `analysis` / `reasoning` requests
- host-run fast-lane traffic targets the external `vLLM` model `qwen3.6-27b-fast`
- simple general tasks, including free-tier traffic, can also select local `vLLM` models such as `qwen3.6-27b-fast` or `mistral-7b` through normal capability/scoring/rule routing
- if a cloud model fails on the non-streaming API path, inference can fall back to a local model when one is configured
- if `qwen3.6-27b-fast` is temporarily unavailable, host-run config allows fallback to `mistral-7b` only for simple small text requests that are not attachment-heavy, tool/RAG-required, or complex reasoning
- fast-lane routing is explicit-SLA only: set `metadata.requires_low_latency: true`, `metadata.latency_sla: "low"` or `"interactive"`, use API `priority >= 4`, or use Slack `/llm fast <query>`
- fast-lane requests still need to be simple enough for the configured fast-lane model; complex reasoning, long-context, and attachment-heavy requests stay on the normal capability-aware path

The compose runtime config in [config/config.compose.yaml](config/config.compose.yaml) is intentionally cloud-only:

- it does not start a local `vLLM` server
- it disables local-model scoring bias so the API does not route to a non-existent local model

## Single-GPU vLLM Fast Lane

The checked-in host config can route explicit low-latency text requests to
`qwen3.6-27b-fast`, but this repository does not manage the GPU model server.
Start vLLM separately before running the API:

```bash
vllm serve Qwen/Qwen3.6-27B-FP8 \
  --served-model-name qwen3.6-27b-fast \
  --host 0.0.0.0 \
  --port 8001 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 8192 \
  --language-model-only \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --enable-prefix-caching \
  --generation-config vllm \
  --speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":2}'
```

MTP speculative decoding is enabled by the vLLM `--speculative-config` flag.
The router only sends OpenAI-compatible chat completion requests to the endpoint
configured under `inference.vllm`.

Recommended single-card target:

- 40-48GB VRAM
- text-only coding/chat requests
- `16K-32K` context
- low concurrency; if startup OOMs, lower `--max-num-seqs` to `2`, then lower `--max-model-len` to `16384`

Smoke checklist:

```bash
curl http://127.0.0.1:8001/health
curl http://127.0.0.1:8001/v1/models
curl -X POST http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.6-27b-fast","messages":[{"role":"user","content":"Write a tiny Python add function."}],"max_tokens":128,"temperature":0.3}'
curl -X POST http://localhost:8080/route \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-api-key" \
  -d '{"query":"Write a tiny Python add function.","user_id":"test-user","metadata":{"requires_low_latency":true}}'
```

For benchmarking, run the same vLLM server once with
`--speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":2}'`
and once without it, then compare vLLM serving latency plus `/route` end-to-end
latency on the same prompt set.

## vLLM Serving Pool

The application can either point `inference.vllm.base_url` at an external
[vLLM Production Stack](https://docs.vllm.ai/projects/production-stack/en/latest/)
router, or use the repo-local provider pool by configuring multiple
OpenAI-compatible vLLM endpoints. The old single `base_url` / `host` / `port`
config remains valid and is normalized to one endpoint.

The repo-local pool improves health/failover/observability with one endpoint.
Tail-latency, queue spillover, prefix-cache locality, and model isolation only
become meaningful when two or more serving endpoints are reachable.

Example two-endpoint Qwen pool:

```yaml
inference:
  vllm:
    api_mode: chat_completions
    routing_strategy: least_outstanding_prefix_aware
    metrics_scrape_enabled: true
    health_check_interval_seconds: 15
    failure_cooldown_seconds: 30
    metrics_refresh_seconds: 5
    prefix_affinity_ttl_seconds: 300
    endpoints:
      - name: qwen-a
        base_url: http://127.0.0.1:8001
        models: [qwen3.6-27b-fast]
        weight: 1.0
        max_outstanding: 4
        health_path: /health
        metrics_path: /metrics
        prefix_cache_enabled: true
      - name: qwen-b
        base_url: http://127.0.0.1:8002
        models: [qwen3.6-27b-fast]
        weight: 1.0
        max_outstanding: 4
        health_path: /health
        metrics_path: /metrics
        prefix_cache_enabled: true
```

Pool behavior:

- endpoints with a non-empty `models` list only serve those model names
- unhealthy endpoints are skipped until their cooldown expires
- outstanding request count and optional vLLM `/metrics` signals influence endpoint choice
- repeated prompt prefixes prefer the same healthy, non-saturated endpoint for best-effort prefix-cache locality
- prefix-aware routing is process-local in this app; use an external vLLM Production Stack router if you need a dedicated serving gateway
- endpoint pool failover keeps the same selected model; cross-model fallback such as `qwen3.6-27b-fast` to `mistral-7b` is controlled separately by `inference.vllm.model_fallback`

Pool smoke checklist:

```bash
curl http://127.0.0.1:8001/health
curl http://127.0.0.1:8002/health
curl http://127.0.0.1:8001/v1/models
curl http://127.0.0.1:8002/v1/models
curl -X POST http://localhost:8080/route \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-api-key" \
  -d '{"query":"Write a tiny Python add function.","user_id":"test-user","metadata":{"requires_low_latency":true}}'
```

To check queue failover, stop one vLLM endpoint and resend the same `/route`
request. To check prefix affinity, send repeated requests with the same long
stable prefix and inspect provider health output for endpoint outstanding counts
and last errors. vLLM exports request and KV/cache metrics on `/metrics`; the
pool reads `vllm:num_requests_running`, `vllm:num_requests_waiting`, and
`vllm:gpu_cache_usage_perc` when `metrics_scrape_enabled` is true.

## Provider Capacity Scheduler

Provider guardrails and the provider scheduler handle different layers:

- routing guardrails influence which model/provider the router selects
- `inference.scheduler` controls whether a selected provider/model may be called now
- provider/model active request limits, request rate, and token budgets still come from `api.rate_limiting`
- scheduler queues are per provider/model and ordered by explicit low-latency intent, request priority, user tier, then age
- scheduler-managed retry and circuit-breaker state protect providers from retry storms and repeated unhealthy calls

The `/route` API remains synchronous. If provider capacity is unavailable and no
safe local fallback applies, scheduler rejection bubbles through the existing
admission response path, including `Retry-After` when present.

## API Surface

Public health endpoints:

- `GET /live`
- `GET /ready`
- `GET /health`

Protected endpoints:

- `POST /route`
- `GET /metrics`
- `GET /dashboard`
- `GET /dashboard/logs`

API key auth is enabled by default. The accepted keys come from `LLM_ROUTER_API_KEYS`.

Example:

```bash
curl -X POST http://localhost:8080/route \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-api-key" \
  -d '{"query": "Summarize this design", "user_id": "test-user"}'
```

Web search example, when `tools.web_search.enabled` is true and `TAVILY_API_KEY` is set:

```bash
curl -X POST http://localhost:8080/route \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-api-key" \
  -d '{
    "query": "What is the latest OpenAI news today?",
    "user_id": "test-user",
    "tool_policy": "required",
    "allowed_tools": ["web_search"],
    "web_search_options": {"max_results": 3}
  }'
```

Successful web-search responses include `sources[]` and a `web_search` entry in
`tool_calls[]`. If Tavily is not configured or a search fails, the request still
falls back to a normal model answer and records the structured tool error.
Search results are deduplicated by normalized URL, capped per source domain, and
can exclude configured `blocked_domains`. Current-info queries automatically ask
Tavily for fresher/news-oriented results.
The follow-up designs for constrained URL reading and multi-tool orchestration live
in [docs/tools/url_fetch_design.md](docs/tools/url_fetch_design.md)
and [docs/tools/tool_runner_roadmap.md](docs/tools/tool_runner_roadmap.md).

## Slack Behavior

The Slack bot no longer replies to every channel message.

It responds only to:

- `app_mention`
- slash commands such as `/llm help` and free-form queries such as `/llm explain this error`
- replies inside an active bot thread

Allowed Slack channels can be configured by channel name or channel ID.

Slack file attachments on message / mention events are converted into `QueryRequest.attachments`.
Files up to the configured size limit are downloaded with the bot token; text-like files are inlined into provider prompts, while larger or binary files keep metadata and private URLs only.

Slack tiering:

- `slack.user_tiers.overrides` maps Slack user IDs to `free` / `premium` / `enterprise`
- `slack.rate_limiting.by_tier` applies tier-specific hourly and burst limits;
  chat queries and Agent requests each get these limits in a bucket of their own
- model visibility respects the routed model's tier access rules

Slack state backends:

- `memory`: process-local only
- `file`: persists a JSON snapshot to the configured path
- `redis`: persists per-user, per-rate-limit, per-conversation, and per-thread keys for multi-process durability

Persisted Slack state includes:

- user tier and preferences
- rate-limit counters
- conversation history
- active bot thread tracking

Slack per-user memory:

- disabled by default; enable with `slack.memory.enabled: true`
- stores only explicit `/llm remember <text>` entries in the first version
- retrieves memories with hybrid keyword + Redis Stack vector search before a Slack query
- scopes memory by `team_id:user_id` when Slack provides the workspace ID
- stores memories as channel-scoped by default; use `--global` for cross-channel preferences
- injects only global memories plus memories saved in the current channel
- falls back to keyword-only search if embedding generation fails
- memory management commands should be used as Slack slash commands so responses stay ephemeral

Memory commands:

- `/llm remember <text>` saves a channel-scoped long-term memory for the current Slack user
- `/llm remember --global <text>` saves a cross-channel user preference memory
- `/llm memories [query]` lists or searches current-channel and global memories
- `/llm memories --global [query]` lists or searches global memories only
- `/llm memories --all [query]` lists or searches all memories for the current user
- `/llm forget <memory_id>` deletes one memory
- `/llm forget all` deletes all memories for the current user

Memory storage should not share the response-cache Redis DB. The default runtime
separates Redis usage as response cache DB 0, policy cache DB 1, Slack state DB 2,
and memory DB 3. For production, prefer a dedicated Redis Stack service/instance
for `slack.memory.redis` so vector/hash memory data cannot evict response cache
entries through Redis `maxmemory` policy. Host-run config uses `localhost:6380`
for Redis Stack; compose config uses the internal `redis-stack:6379` service.

Redis Stack smoke test:

```bash
make smoke-redis-stack-memory
```

This starts the dedicated `redis-stack` Docker service, creates a RediSearch vector
index through the real `RedisStackMemoryStore`, writes explicit memories, performs
hybrid retrieval, verifies deterministic context formatting, and deletes the smoke
test data/index. The service maps to host port `6380` so it does not collide with
the regular response-cache Redis on `6379`.

## Quick Start

### Slack Chat and Pi Coding Agent Demo

This is the smallest live demo with two execution modes in the same Slack bot:
normal queries use the existing Python ModelRouter, while `/llm agent <task>`
uses Pi's coding-agent runtime with isolated `read`, `write`, `edit`, `bash`,
`grep`, `find`, `ls`, and read-only `lsp` tools.
Chat mode keeps the single OpenAI demo route; Agent sessions can explicitly use
an allowlisted OpenAI, Anthropic, or OpenCode Go model. Redis, Kafka, ClickHouse, Flink, RAG, Tavily
web search, response cache, and the provider scheduler are disabled in
[config/config.demo.yaml](config/config.demo.yaml).

Agent monitoring can be enabled separately through the optional
[observability overlay](docker-compose.agent-observability.yaml). It captures
official Pi usage and session data through a SQLite outbox into Kafka/ClickHouse,
and adds OTEL traces, Grafana, and owner feedback. See the
[setup and verification guide](docs/plans/coding-agent-observability.md).

Repository profiles can additionally enable isolated verification, a fresh Sol high
grader, bounded repairs and owner-approved CI repair draft PRs. See the
[verification and CI repair guide](docs/agent-verification-ci.md) for setup and
the boundaries between local tests and live integration acceptance. A profile's
checks share a container only when the Docker host's `kernel.yama.ptrace_scope`
is 1 or more; otherwise one check could tamper with another's result, so the
runtime gives each check its own container.

1. In Slack, create an app **from a manifest** and paste
   [slack/app-manifest.demo.yaml](slack/app-manifest.demo.yaml).
2. Install the app to the workspace. When updating an existing demo app,
   re-apply the manifest and reinstall it so the message shortcut and the
   `lists:read` and `files:write` scopes are granted (`files:write` is needed
   for **Download patch**).
3. Under **Basic Information → App-Level Tokens**, generate an app token with
   `connections:write`. Keep the resulting `xapp-` token.
4. Invite the bot to `#ai-testing`. If you use another channel, update
   `slack.channels` in the demo config.
5. Install the pinned Pi runtime dependencies, build the four local images,
   and fetch the pinned official GitHub MCP image once:

```bash
make demo-agent-install
make demo-agent-images
```

The image target verifies the pinned plugin and Skill checksums, builds the hardened Agent
image, and records that exact local image digest in a gitignored copy of the locks under
`.pi-agent-runtime/locks/` (the tracked `agent-runtime/*.lock.json` files are never rewritten),
together with an `image_manifest`: SHA-256 hashes, computed inside the image, of every
extension (including the policy), plugin and Skill it loads and one digest of its compiled
sources. Locking refuses an image built from a different tree than the checkout, and the
runtime refuses to start when the image's manifest differs from the lock.
At startup the runtime also compares the sources the image was built from (`src`,
`prompts`, `extensions`, `plugins`, `skills`, `skills.lock.json`) with this checkout. An image built
before a code change is refused with the stale files listed and
`rebuild and relock it: make demo-agent-images`; rerun the target after every
`agent-runtime` change. `scripts/run_slack_demo.sh` points the runtime at those copies and
exits with `Run: make demo-agent-images` when one is missing or pins another image;
`scripts/run_slack_demo.sh --check` runs the same checks (settings present, images built,
image and locks matching this checkout) without starting anything. Run the launcher as a
regular host user, not root, so the container can write only to that user's
dedicated worktree and Pi session directory.

6. Create the local secret file:

```bash
cp config/demo.env.example .env.demo
```

Fill in `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `SLACK_BOT_TOKEN`, and
`SLACK_APP_TOKEN`. Add `ANTHROPIC_API_KEY` or `OPENCODE_API_KEY` only when you
want those optional Agent providers. The full demo profile enables Jev routing
with `PI_AGENT_JEV_MODE=on`; use `shadow` when you want to collect decisions
without changing the selected model.
The OpenRouter key stays in the host Agent Runtime and is removed from the
Slack worker environment. Pi 1.8.0 can also use Jev during a run for typed
classification through its built-in `codemode` classifier API. Enable that
separately with:

```bash
PI_AGENT_JEV_CLASSIFIER_MODE=on
PI_AGENT_JEV_CLASSIFIER_MAX_CALLS=8
```

This enables `builtin:codemode` and the pinned
`openrouter/typesafe/jev-1.13` classifier. The Agent container receives a
short-lived token limited to that classifier, the current run, an expiry, and
the configured call budget. The real OpenRouter key stays in the host runtime
and model gateway. Classifier output may guide analysis, classification, and
ranking; write, shell, approval, deployment, and deletion policy continues to
be enforced outside the model. Then start the demo:

```bash
make demo-slack
```

### Read-only MCP and Codemode

MCP is disabled by default. Pi loads only the trusted registry compiled into
the Agent image; repository `.pi/mcp.json` files are ignored. Enable one server
at a time after its credentials and dependencies are ready:

```bash
PI_AGENT_MCP_MODE=read_only
PI_AGENT_MCP_SERVERS=github
MCP_GATEWAY_SIGNING_SECRET=replace-with-a-long-random-secret
```

The registry supports four read-only servers:

| Server | Exposure | Purpose |
| --- | --- | --- |
| GitHub | direct + Codemode | Repository files, code search, issues, pull requests, Actions logs, and security alerts |
| ClickHouse | Codemode | De-identified aggregate Agent latency, usage, cost, test, and trace metrics |
| Context7 | Codemode | Version-specific public package documentation |
| CodeGraphContext | Codemode | Lazy, run-scoped code relationship, dead-code, and complexity analysis |

GitHub keeps the small, frequent tools `get_file_contents`, `search_code`,
`issue_read`, and `pull_request_read` directly visible to the model. List
operations, Actions and job logs, and code, Dependabot, and secret scanning
alerts are searched and called inside Codemode so Pi can combine results before
adding a bounded summary to its context.

For GitHub, create a repository-scoped GitHub App with read access to
**Contents**, **Issues**, **Pull requests**, **Actions**, **Code scanning
alerts**, **Dependabot alerts**, and **Secret scanning alerts**. Install it only
on repositories Pi may inspect, then set:

```bash
PI_AGENT_GITHUB_REPOSITORIES=owner/repository
GITHUB_APP_ID=123456
GITHUB_APP_INSTALLATION_ID=12345678
GITHUB_APP_PRIVATE_KEY_PATH=/absolute/path/to/github-app.private-key.pem
```

The repository list is comma-separated. The current checkout's `origin` must
match one entry. The GitHub gateway also receives this list and mints
installation tokens limited to those repositories (which must share one owner)
and to the read permissions above. Each HTTP MCP runs behind its own gateway, credential set,
derived signing key, and network boundary. Pi receives only a short-lived token
bound to the server, run, session, Slack user, scope, exact tools, call budget,
and expiry. The GitHub server also runs in read-only and lockdown mode, and the
gateway checks the repository and exact tool allowlist again.

ClickHouse exposes only five de-identified aggregate views in the `agent_mcp`
database. Context7 accepts package, version, and documentation questions only.
CodeGraph creates a bounded sanitized mirror of the current worktree on first
use, indexes it outside the worktree, and deletes its mirror, index, and child
process with the run. All MCP results are treated as untrusted data and reduced
before they enter the model context.

Add servers gradually with a comma-separated list, for example
`PI_AGENT_MCP_SERVERS=github,clickhouse`. The legacy `github_read_only` mode is
still accepted for GitHub-only deployments. Returning `PI_AGENT_MCP_MODE` to
`off` removes all MCP access from new Agent containers. Issue and pull request
writes, workflow dispatch, artifact download, database mutation, repository
settings, and arbitrary graph queries remain unavailable. See the
[Codemode MCP setup and rollout guide](docs/pi-codemode-mcp.md) for server
credentials, network boundaries, ClickHouse initialization, rollout order, and
cleanup behavior.

`make demo-slack` starts a loopback-only host orchestrator, a model-only gateway,
and the Slack worker. It creates an internal Docker network so Agent containers
cannot reach the general internet. The gateway owns the real provider keys; each
Agent prompt receives only a short-lived token bound to one allowlisted provider,
model, API protocol, run ID, and reasoning setting. All managed processes and
containers are stopped together. No public
webhook or tunnel is required because the app uses Socket Mode.

Try these two paths:

- `/llm explain Transformer` — normal Chat mode through ModelRouter.
- `/llm agent 找出一個測試缺口並修正` — starts a stateful Pi coding agent in
  a dedicated branch, host worktree, and hardened container. Read-only tools and
  edits inside that worktree run automatically; non-allowlisted shell commands
  need an owner-only Slack approval, and so do allowlisted test commands once
  the run has changed test configuration. Nothing is committed until the owner
  approves the final diff (see below).
- `/llm agent --discuss <question>` — read-only discussion of the project, with no
  verification or commit. `--implement` asks for changes explicitly, and
  `--workflow` runs the [structured investigation](docs/agent-structured-workflow.md)
  before the writer.
- From an existing Slack message or thread, open the message actions menu and
  choose **Run Pi Agent**. The modal lets the owner enter a task, choose a cached
  configured Agent model, and include a bounded snapshot of that thread.
- `/llm agent --no-thread-context <task>` explicitly starts without loading
  previous Slack thread messages.
- `/llm agent --model openai/gpt-5.6-sol 找出測試問題` — creates a session fixed
  to Sol at `max` effort. Other explicit choices are `openai/gpt-5.6-luna`,
  `anthropic/claude-sonnet-5-5`, `anthropic/claude-opus-5-5`, and
  `opencode-go/deepseek-v4-pro`.
  Explicit-model sessions stay fixed. Automatic sessions can choose Luna or
  Sol again for each follow-up run.
- `/llm agent /skill:test-gap 找出一個測試缺口並修正` — explicitly invokes
  the bundled `test-gap` Skill. Pi may also select it from its description and
  read that exact immutable `SKILL.md` automatically.
- Reply normally inside that bot thread to continue the same Pi session. A reply
  may start with `--discuss`, `--implement`, or `--workflow`. A discussion stays
  read-only until a reply passes `--implement`.
- `/llm agent status`, `/llm agent stop`, and `/llm agent close` inspect or
  control your latest session without consuming query quota.
- `/llm agent resume <run_id>` resumes an interrupted structured workflow (or
  structured CI repair) that stopped before its writer started. Its status
  message, approvals and result go to the run's own thread wherever you run
  the command; when the bot cannot find that thread, it opens a new one in the
  current channel. `/llm agent repair-ci <PR_URL|RUN_ID>` and
  `/llm agent publish-repair <RUN_ID>` drive owner-approved CI repairs (see the
  [verification and CI repair guide](docs/agent-verification-ci.md)).

With Jev enabled, only the current task text (up to 4,000 characters) goes to
OpenRouter. High-confidence read-only work uses Luna `low`, a small patch uses
Luna `medium`, and complex work uses Sol `high`. Unclear, low-confidence, or
failed classifications use Luna `max`. The full Slack bootstrap context goes
only to Pi. Run records expose the decision, latency, selected model, and
estimated cost without retaining routing text. Before enabling `on`, collect
at least 50 `shadow` decisions and compare 20 tasks in each of the three
categories against Luna `max` on isolated worktrees. Enable automatic routing
only if eligible tasks finish at least 10% faster at the median with no quality
regression; require the complex-task Sol group to improve separately. Confirm
the OpenAI key can call Sol before that trial.

Each new coding prompt counts as one Slack query; internal model turns and tools
do not. Agent requests and chat queries are rate-limited in separate buckets
with the same limits, so a burst of one never blocks the other. Each user may
run one Agent prompt at a time by default
(`agent.max_active_runs_per_user`). Every Agent run has a status message that
Slack keeps up to date, at most every 10 seconds: phase, turns, tool calls,
cost, and the time elapsed since the run started. A new `/llm agent` thread
uses its first message, and the **Run Pi Agent** shortcut reuses its "loading"
message. Other runs (follow-up replies, an `@`-mention or `!llm agent`
message, **Needs changes**, `agent resume`, and **Resume from patch**) post one
as a reply in the run's thread. Status messages keep updating after a bot
restart. Approval and result messages mention the owner.

When the writer finishes, Slack posts a **Deliver / Discard** card with the
changed files and diff stat. It expires after 30 minutes by default
(`PI_AGENT_DELIVERY_TTL_MS`) and survives a runtime restart as long as its
session does; a card that expired while the runtime was down, or whose session
was closed or expired, fails with the patch kept. Delivery also fails if the
worktree changed after the card was posted. **Deliver** commits on the
`pi-agent/...` branch and Slack shows the commit and cherry-pick command. The
runtime never pushes, merges, or modifies the current checkout. Discarded,
cancelled, failed, and timed-out prompts roll their isolated worktree back to the
previous successful commit; when a patch was kept first, the result offers
**Download patch** and **Resume from patch** (which starts a new run on a clean
worktree with that patch applied). Agent failures never silently fall back to
Chat mode. With `agent.feedback_enabled` (on in the demo config), every result
also has **Accept result** and **Needs changes**; the latter asks for a reason
and can continue the session with your comment. Feedback is stored through
telemetry, so the buttons are hidden while the runtime reports telemetry as
disabled (`PI_AGENT_TELEMETRY_ENABLED=false`, as in the minimal demo).

The demo bot keeps its Slack state in `.pi-agent-runtime/slack_state.json`
(`slack.state_backend: file`), so a bot restart resumes monitoring runs it was
tracking and does not repost CI notifications.

Each session's worktree is backed by its own bare Git mirror under
`<PI_AGENT_WORKTREE_ROOT>/mirrors/`. The mirror holds only the baseline commit's
history and the session branch. The container mounts that mirror read-only and
never the host repository's Git directory, so the agent cannot read other
branches, other sessions' commits, or the host `.git/config`. Delivery commits
on the host, then fetches the branch into the main repository, so the branch
and its commits stay there after the session closes. Closing a session deletes
its mirror, plus the main-repository branch if it never moved past the
baseline. The isolation has a disk cost: every session stores a full copy of
the baseline history, about the size of the repository's packed objects.
Mirrors cannot use Git alternates to share objects, because alternates would
expose every object in the host repository. Sessions saved before mirrors
existed keep using the shared metadata until they close.

Agent bootstrap context is read-only reference data. The default limits are 20
messages, 10 resources, 4,000 message characters, 8,000 resource characters,
and 12,000 characters total. UTF-8 text/code files and up to 100 current Slack
List rows can be included. Binary files are represented only by skipped-resource
warnings. Canvas uses the title, metadata, and Slack-provided AI summary when
available; the public Canvas API does not provide a reliable full-body export,
so the body is reported as unavailable. Context fetch failures are visible in
Slack; with the demo's `fail_open: true`, the Agent starts task-only instead of
silently guessing what the missing thread contained.

The bundled tools are `read`, `write`, `edit`, `bash`, `grep`, `find`, and `ls`.
The locked `lsp` plugin adds diagnostics, definition, references, hover,
document-symbol, and workspace-symbol queries for TypeScript/JavaScript and
Python. It bundles exact versions of `typescript-language-server` and `pyright`,
rejects paths outside the worktree or protected files, caps responses, and does
not expose rename, code actions, execute-command, or workspace edits.
Extensions, plugins, and Skills are discovery-disabled. Only plugins pinned in
`agent-runtime/plugins.lock.json` and Skills pinned in
`agent-runtime/skills.lock.json` are loaded by explicit container arguments.
The runtime validates each Skill's name, exact version, path, frontmatter, and
SHA-256 checksum before accepting coding runs. The model may read only the exact
approved `SKILL.md` paths outside the worktree; write/edit access remains blocked.
Plugins and Skill instructions remain trusted content and are contained to reduce
host impact, not treated as sandbox boundaries by themselves.

To add another Skill, place its reviewed `SKILL.md` under
`agent-runtime/skills/<name>/`, add an exact-version entry and SHA-256 checksum
to `agent-runtime/skills.lock.json`, then rebuild with `make demo-agent-images`.
There is no Slack or runtime install/update command; a checksum mismatch makes
health unhealthy and blocks new Agent runs.

### Prerequisites

- Python 3.9+
- Node.js 22.19+
- Docker / Docker Compose
- OpenAI and/or Anthropic API key if you want live model responses
- optional GPU and local model server if you want `vLLM`

### Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

### Environment

Minimum useful env vars:

```bash
export LLM_ROUTER_API_KEYS=dev-api-key
export OPENAI_API_KEY=your_openai_key
export ANTHROPIC_API_KEY=your_anthropic_key
export TAVILY_API_KEY=your_tavily_key
export LLM_ROUTER_WEB_SEARCH_ENABLED=true
export SLACK_BOT_TOKEN=xoxb-your-slack-token
export SLACK_APP_TOKEN=xapp-your-slack-app-token
```

## Running Locally

### Option 1: Full Stack With Docker Compose

The root [docker-compose.yml](docker-compose.yml) starts:

- Redis
- Kafka
- ClickHouse
- API container
- worker container
- Flink JobManager / TaskManager

Start it:

```bash
docker compose up -d --build
```

Useful commands:

```bash
docker compose ps
docker compose logs -f api workers
docker compose config
```

Compose uses [config/config.compose.yaml](config/config.compose.yaml).
Set `LLM_ROUTER_WEB_SEARCH_ENABLED=true` plus `TAVILY_API_KEY` in `.env` to enable
Tavily web search without editing the checked-in config.

After the API is healthy, smoke test the web-search path:

```bash
make smoke-web-search
```

To verify graceful fallback with web search disabled or without a Tavily key, run:

```bash
python scripts/web_search_smoke.py --expect tool-error
```

### Option 2: Host-Run API / Workers

Start infra only:

```bash
docker compose up -d redis kafka clickhouse
```

Start the API:

```bash
python main.py start-api --dev --config config/config.yaml
```

Start background workers:

```bash
python main.py start-workers --config config/config.yaml
```

Run everything in one process:

```bash
python main.py start --config config/config.yaml
```

## Configuration Files

- [config/config.yaml](config/config.yaml): host-run configuration, includes optional local `vLLM`
- [config/config.compose.yaml](config/config.compose.yaml): compose runtime configuration, uses service names like `redis`, `kafka`, `clickhouse`
- [config/config.demo.yaml](config/config.demo.yaml): Slack Chat and Pi Agent demo with the general data pipeline disabled
- [config/demo.env.example](config/demo.env.example): Jev, Agent, MCP, and observability environment template
- [docker-compose.agent-mcp.yaml](docker-compose.agent-mcp.yaml): optional read-only MCP gateways and ClickHouse aggregate-view initialization

Important defaults in `config/config.yaml`:

- API auth enabled with `X-API-Key`
- Redis cache enabled for inference responses
- Slack state backend defaults to `memory` and can be switched to `file` or `redis` (the demo config uses `file`)
- pipeline disabled by default for host-run config
- Streamlit enabled in host config, but not started by root compose

## Repository Layout

```text
.
├── agent-runtime/
│   ├── src/
│   ├── extensions/
│   └── Dockerfile.*
├── main.py
├── docker-compose.yml
├── docker-compose.agent-mcp.yaml
├── config/
│   ├── config.yaml
│   ├── config.compose.yaml
│   ├── config.demo.yaml
│   └── demo.env.example
├── docs/
│   └── pi-codemode-mcp.md
├── docker/
│   ├── Dockerfile
│   ├── requirements-runtime.txt
│   └── flink/
│       └── Dockerfile
├── flink/
│   └── analytics_job.py
├── slack/
│   ├── bot.py
│   └── bot_real.py
├── src/
│   ├── llm_router_part1_router.py
│   ├── llm_router_part2_inference.py
│   ├── llm_router_part3_pipeline.py
│   ├── llm_router_part3_policy.py
│   ├── llm_router_part4_monitor.py
│   └── utils/
└── tests/
```

## Testing

Run the main regression suite:

```bash
python -m pytest tests/test_router.py tests/test_inference.py tests/test_main.py tests/test_slack_helpers.py tests/test_schema.py tests/test_pipeline.py -q
```

Run all tests:

```bash
python -m pytest tests -q
```

Useful focused suites:

```bash
python -m pytest tests/test_main.py -q
python -m pytest tests/test_slack_helpers.py -q
python -m pytest tests/test_pipeline.py -q
```

`pytest.ini` disables built-in capture because the current local macOS / conda base combination can crash on `readline`.

Agent runtime (TypeScript):

```bash
npm --prefix agent-runtime ci
npm --prefix agent-runtime run typecheck
npm --prefix agent-runtime test
npm --prefix agent-runtime run lint
```

Docker-backed suites are opt-in with `PI_AGENT_DOCKER_INTEGRATION=1`; point
`PI_AGENT_TEST_AGENT_IMAGE` at an image built from the current tree, and
`PI_AGENT_VERIFICATION_TEST_IMAGE` at a verification image, or the tests that
need one are skipped. The Kafka/ClickHouse integration tests are opt-in with
`AGENT_OBSERVABILITY_INTEGRATION=1`; the `agent-integration` job in
`.github/workflows/tests.yml` shows the services and variables they need. See
[AGENTS.md](AGENTS.md) for the full command list and the live-eval budget rules.

## Notes And Limitations

- root compose does not start a local `vLLM` model server
- monitoring in this repo is API/dashboard-oriented; root compose does not start Grafana or Prometheus UI services
- Slack `redis` backend is the right choice for durability, but true production rollout still needs secret management and runtime ops hardening

## Deployment Notes

`python main.py deploy --output .` can generate deployment artifacts, but the checked-in repo should be treated as the source of truth for local development, not the generated templates.

### RAG on S3 and SQS

The default RAG ingestion path remains `local + redis_stream`. Production can independently migrate source documents to S3 and then ingestion work to SQS:

```yaml
rag:
  enabled: true
  storage:
    backend: s3
    s3:
      bucket: slack-llm-router-production-rag-ACCOUNT_ID
      region: us-west-2
      environment: production
  ingestion_queue:
    enabled: true
    backend: sqs
    sqs:
      queue_url: https://sqs.us-west-2.amazonaws.com/ACCOUNT_ID/slack-llm-router-production-rag
      region: us-west-2
```

Create the AWS resources with the checked-in module under `infra/aws/rag`, and attach its API and worker IAM policy outputs to the corresponding workloads. AWS credentials are resolved only through boto3's standard workload credential chain.

For direct uploads, call `POST /rag/uploads` with the filename, byte length, and base64-encoded SHA-256 digest. Upload using the returned signed PUT request and headers, then call `POST /rag/uploads/{job_id}/complete`. Existing `/rag/documents` requests remain supported as an API-proxied compatibility path.

The live smoke test is intentionally disabled unless it is pointed at an isolated bucket and queue:

```bash
RAG_AWS_SMOKE_CONFIRM=1 \
RAG_AWS_BUCKET=... \
RAG_AWS_QUEUE_URL=... \
AWS_REGION=us-west-2 \
python -m pytest tests/test_rag_aws_live.py -q
```

The reproducible worker-scaling benchmark is documented in
[`docs/rag-s3-sqs-benchmark.md`](docs/rag-s3-sqs-benchmark.md). It drives the
full presign, S3 PUT, complete, SQS, worker, and terminal-poll workflow rather
than treating upload creation as a single endpoint load test.
