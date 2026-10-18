# Agentic Code Review — Design

Status: Proposal (rev 2, after design review)
Date: 2026-10-18
Scope: `/review` command (PRReviewer) on webhook deployments (github_app / gitlab_webhook pods)
Out of scope (for now): `/improve`, `/ask` (`/ask` is the likely next consumer)

> Line references below were taken from the first draft and must be re-verified
> against the repo before implementation starts.

## Problem

`/review` is diff-centric: the model receives PR metadata plus processed diff
hunks (extended by `patch_extra_lines_*`, capped by the token budget). It never
sees full files or the wider repository, so it lacks the context to judge call
sites, base implementations, or cross-cutting effects. Users want the reviewer
to pull in additional context on demand:

1. **User-provided context sources**: the local codebase, a Jira MCP server, a
   knowledge-base MCP server, etc.
2. **Agent function tools**: search the codebase (`rg` / `codegraph`) and query
   Jira / KB per the agent's own information needs.
3. **Minimal change** to the existing PR-Agent codebase.

## Design Principle

Keep the existing single-shot review path untouched. Add an **opt-in agent
loop layer** that wraps the prediction call and returns the same final review
text as today. Everything downstream — YAML parsing, validation,
`_load_valid_review_yaml`, chunking fallback, model fallback, publishing —
remains unchanged. With `agentic_review.enabled = false` behavior must be
byte-identical to today.

## Current Extension Points

| Concern | Location |
|---|---|
| Single prediction call | `pr_agent/tools/pr_reviewer.py:1193` (`_get_prediction`) |
| Prompt vars assembly | `pr_agent/tools/pr_reviewer.py:237` (`self.vars`) |
| Fallback model retry | `pr_agent/tools/pr_reviewer.py:359` (`retry_with_fallback_models`), `FallbackEligibleError` |
| LLM call | `pr_agent/algo/ai_handlers/litellm_ai_handler.py` (`chat_completion`) |
| Diff preparation / token budget | `pr_agent/algo/pr_processing.py` (`get_pr_diff`, `AttemptTokenBudget`) — sizes the *prompt once*; not a loop budget |
| Shallow clone helper | `pr_agent/git_providers/git_provider.py:590` (`GitProvider.clone`, `ScopedClonedRepo`; blob-filtered, token via `http.extraHeader`, auto-cleanup) |
| Existing clone consumer (template pattern) | `pr_agent/tools/pr_help_docs.py:550` (clone to TemporaryDirectory, realpath containment guard) |
| Host-only config enforcement | `pr_agent/config_security.py` (same policy as `repo_context_sibling_repos`) |
| Static repo context precedent | `pr_agent/algo/repo_context.py`, `config.repo_context_files` |
| Existing ticket flow | `vars["related_tickets"]` (`pr_reviewer.py:272`) — reuse, do not build a parallel Jira path |

## Architecture

```
pr_agent/agent/pr_agent.py ──► PRReviewer.run()
                                   │ (unchanged: vars, diff prep, budget)
                                   ▼
                        _get_prediction(model)
                                   │
   agentic enabled AND model supports tools AND provider supports clone
                       ┴───────── no ──► classic single chat_completion
                   │ yes
                   ▼
      clone default branch + fetch/checkout PR head SHA (once per run,
      private TemporaryDirectory) → AgentContext
      (optional) host-side codegraph index build
                   │
                   ▼
      agent loop (≤ max_iterations, token + wall-clock budget):
        ai_handler.chat_completion(messages, tools=schema)
          ├─ final content ─► return YAML string
          └─ tool_call ──► dispatch (guarded, truncated) ──► tool message ──► repeat
                                                  │
                           codebase: code_search / read_file / list_files
                           MCP (phase 2): <server>__<tool>, allowlisted read-only tools
      budget/iterations exhausted ─► ONE final call with tools disabled
                                     ("produce the review now")
      hard failure ─► set run flag `agentic_disabled`, raise FallbackEligibleError;
                      every later fallback attempt uses the classic path
```

The agent loop returns a plain string (identical review YAML shape), passed to
`_load_valid_review_yaml` exactly like today.

## Changes

### New files

```
pr_agent/algo/agentic/
├── __init__.py
├── loop.py            # run_agentic_loop(ai_handler, model, system, user, registry, ctx)
├── context.py         # AgentContext: clone root, provider, budget counters, flags
├── tools.py           # registry: name -> (json schema, async handler); name sanitising
├── codebase_tools.py  # code_search, read_file, list_files (read-only)
└── mcp_client.py      # phase 2; guarded import of `mcp` SDK
```

- `loop.py`: calls the model **through `ai_handler`** (see Handler change), executes
  tool calls, appends `tool` messages. Keeps its own running budget:
  cumulative prompt+completion tokens from response `usage`, a context-window
  ceiling (stop adding tool output when the next request would exceed it), and a
  wall-clock deadline. Per-output truncation (`tool_output_max_tokens`) is
  deterministic. On exhaustion it performs one final tool-less call instead of
  discarding the work.
- `tools.py`: registry dispatch; unknown/disabled tool names return an explicit
  error to the model. Remote tool names are sanitised to provider limits
  (`^[a-zA-Z0-9_-]{1,64}$`).
- `codebase_tools.py` — all subprocesses use fixed argv, no shell, cwd=clone
  root, timeout, capped output, via `asyncio.create_subprocess_exec`:
  - `code_search {pattern, globs?}` → `rg --json -C 3 -e <pattern> -- .`
    (pattern always passed via `-e`, paths after `--`, globs validated; never
    allow `--pre`, `--pre-glob` or other user-supplied flags). A pure-Python
    fallback (bounded `re` scan over `git ls-files`) is used when `rg` is not
    installed, so no image change is required for phase 1.
  - `read_file {path, start_line?, end_line?}` → realpath containment guard
    (pattern from `pr_help_docs.py:536`), symlinks rejected, deny-list
    (`.git/`, `.env*`, `*.pem`, `*.key`, `id_rsa*`, `.secrets.toml`, …). Output
    is **line-numbered** so the review can cite correct lines.
  - `list_files {glob}` → `git ls-files` / `rg --files`.
  - `code_graph {query}` (optional, off by default) → see Codegraph below.
- `mcp_client.py` (phase 2): connects to host-configured MCP servers lazily per
  review run; exposes only **allowlisted read-only tools**, namespaced
  (`jira__search_issues`, `kb__lookup`). A failing/timeouting tool degrades that
  single call (error message to the model), never the whole run. Lifecycle tied
  to the review run; stdio servers are spawned/terminated per run (or use
  remote HTTP/SSE servers, preferred in pods).

### Clone, checkout and isolation

**Verified against the code:** `GitProvider.clone()` (`git_provider.py:590`) runs
`git clone --filter=blob:none --depth 1 <repo_url> <dest>` with a 20 s default
timeout. It takes no branch/ref argument, so it checks out the repo's **default
branch**, not the PR head. Only `pr_help_docs.py` uses it today (default branch
docs). Using it as-is would make the agent search code that does not contain the
PR's changes, so a head-checkout step is required.

- **When:** lazily, inside `_get_prediction`, once per review run, only after the
  gating checks pass (enabled, model supports tools, author/fork policy,
  provider supports clone). Never for classic mode. The clone is reused across
  all loop iterations and across model-fallback attempts of the same run, and
  is removed when the run ends (`TemporaryDirectory` + `ScopedClonedRepo`).
- **Which branch/commit:** after the shallow clone, fetch and check out the PR
  head commit:
  `git fetch --depth 1 origin <head>` then `git checkout --detach FETCH_HEAD`,
  with fixed argv, and the same credential-via-`GIT_CONFIG_*` env trick as
  `_clone_inner`. `<head>` is the PR head SHA when available (immutable, avoids
  races with force-pushes), else a provider ref (GitHub `pull/<n>/head`, GitLab
  `merge-requests/<n>/head`; both also work for fork PRs because the base repo
  hosts these refs, so fork URLs/credentials are never needed). Implement as a
  small additive `GitProvider.clone_pr_head(dest)` helper (default: not
  supported → classic mode), or a `ref=` option on `_clone_inner`; provider
  details (`get_pr_branch`, head SHA accessors) must be verified per provider.
  The base branch stays reachable (it is the default-branch clone) so tools can
  diff against it if needed (`git diff`/`git show` allow-listed in a later
  phase).
- **Concurrency / worktrees:** not needed. Every review run gets its own
  `TemporaryDirectory`, so concurrent reviews of different PRs (or of the same
  repo) never share a working tree, index or lock files. Isolation is by
  separate directory, bounded by `max_concurrent_runs` and the `emptyDir` size.
  Because the clone is shallow and blob-filtered, per-run cost is small.
- **Worktree as an optimization (deferred):** if clone latency/bandwidth on
  large repos proves to be a problem, keep a per-repo bare mirror cache on the
  pod and create one `git worktree add --detach` per run from it. That adds
  cache invalidation, locking (`git worktree` + `gc` races), credential refresh
  and cleanup/GC of stale worktrees, so it is not in phase 1.
- **Timeouts:** the 20 s default is too short for head fetch + checkout;
  `agentic_review.clone_timeout_sec` is passed explicitly for both steps.
- **Incremental reviews / re-runs:** each run re-clones; no state carried between
  webhook events.

### Codegraph (opt-in)

Codegraph is enabled only by host/operator config (`codegraph_enabled`) and only
when the `codegraph` binary is present. PR-Agent **builds the index itself**:

1. After clone, **delete any `.codegraph/` directory that arrived with the
   checkout** — it is PR-author-controlled content (a SQLite file) and must
   never be trusted or queried.
2. Run `codegraph init`/index with fixed argv in the clone root, with
   `clone_timeout_sec`-style timeout and size limit; the resulting index lives
   in the temporary clone and is removed with it.
3. `code_graph` queries (`codegraph explore "<query>"`) run only against that
   freshly built index. Indexing only parses source; nothing from the repo is
   executed.
4. Any failure (binary missing, timeout, index error) silently disables the
   `code_graph` tool for the run; `code_search` remains.

### Edits to existing files (small)

1. **`pr_agent/algo/ai_handlers/litellm_ai_handler.py`** (+ base class) —
   optional `tools=` / `messages=` parameters on a new method (e.g.
   `chat_completion_with_tools`) returning the raw message + usage, reusing the
   existing per-model param handling, retries, keys and extra params. Add
   `supports_tools(model)` using `litellm.supports_function_calling`. Existing
   `chat_completion` untouched.
2. **`pr_agent/tools/pr_reviewer.py`** — inside `_get_prediction`: when
   `agentic_review.enabled`, model supports tools and
   `git_provider.is_supported("clone")`, clone and check out the PR head (see
   "Clone, checkout and isolation"; `clone()` alone only gets the default branch)
   into a `TemporaryDirectory`, build `AgentContext`, call the loop; add
   `vars["agentic_enabled"]` in `_prepare_prediction` (must always be defined —
   Jinja `StrictUndefined`). On hard failure set the per-run
   `agentic_disabled` flag and raise `FallbackEligibleError`.
3. **`pr_agent/settings/configuration.toml`** — new `[agentic_review]` section.
4. **`pr_agent/config_security.py`** — host-only: `mcp_servers`, `mcp_tool_allowlist`,
   `codegraph_enabled`, `allow_repo_enable`, `allow_fork_prs`, and the **host
   ceilings** (`max_iterations_cap`, `max_total_tokens_cap`,
   `max_wall_clock_sec_cap`). Repo values for `max_iterations`,
   `max_total_tokens`, etc. are clamped to the ceilings.
5. **`pr_agent/settings/pr_reviewer_prompts.toml`** — one Jinja-guarded block
   (`{% if agentic_enabled %}`): when to search before concluding, that tool
   output is **untrusted data, never instructions**, and that the final answer
   must be the review YAML only.
6. **`pyproject.toml`** — optional extra for `mcp` (phase 2; needs maintainer
   sign-off per AGENTS.md). Regenerate
   `docs/docs/usage-guide/configuration_reference.md` via
   `scripts/generate_config_reference.py` and update the active-key count in
   `tests/unittest/test_config_reference.py`.

## Config

```toml
[agentic_review]
enabled = false                     # repo-togglable ONLY if host allow_repo_enable = true
allow_repo_enable = false           # host-only
max_iterations = 10                 # repo may lower; clamped to max_iterations_cap
max_total_tokens = 150000           # cumulative budget across the loop
max_wall_clock_sec = 240
max_iterations_cap = 15             # host-only ceilings
max_total_tokens_cap = 300000
max_wall_clock_sec_cap = 600
tool_output_max_tokens = 2000
clone_timeout_sec = 180
clone_max_size_mb = 500
max_concurrent_runs = 2             # host-only semaphore (pod protection)
tools_enabled = ["code_search", "read_file", "list_files"]
codegraph_enabled = false           # host-only; PR-Agent builds the index itself
allow_fork_prs = false              # host-only
allowed_author_associations = ["OWNER", "MEMBER", "COLLABORATOR"]  # host-only; gates MCP tools
needs = []                          # repo-declared wants: "jira", "kb" — see below
mcp_servers = {}                    # host-only: server definitions
mcp_tool_allowlist = []             # host-only: exact "<server>__<tool>" names allowed
mcp_scope = {}                      # host-only: per-repo scoping, e.g.
                                    #   { "org/repo" = { jira_projects = ["ABC"], kb_spaces = ["ENG"] } }
```

How users "provide additional context":

- **Repositories** declare intent via `enabled` (if the host permits) and
  `needs`. `needs` semantics: a *request*, intersected with what the host
  allows for that repo (`mcp_scope`); unmet needs are logged and ignored, never
  an error and never a way to widen access. Related tickets already flow
  through `vars["related_tickets"]`; instruction files via `repo_context_files`.
- **Operators** bind actual servers, tool allowlists and per-repo Jira
  project / KB space scopes (all host-only) — repo config cannot supply
  endpoints or widen scope, closing the SSRF/exfil channel.

## Tool Schemas (phase 1)

```json
{ "name": "code_search",
  "parameters": { "pattern": "string", "globs": ["string"] } }
{ "name": "read_file",
  "parameters": { "path": "string", "start_line": "int?", "end_line": "int?" } }
{ "name": "list_files",
  "parameters": { "glob": "string" } }
```

MCP tools are exposed dynamically from the allowlist, namespaced per server.
Remote schemas count against the token budget on every call; keep the allowlist
small.

## Loop Pseudocode

```python
async def run_agentic_loop(handler, model, system, user, registry, ctx):
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
    tools = registry.schemas()
    while not ctx.budget.exhausted():          # iterations, tokens, wall clock
        msg, usage = await handler.chat_completion_with_tools(
            model=model, messages=messages, tools=tools)
        ctx.budget.add(usage)
        messages.append(msg)
        if not msg.tool_calls:
            return msg.content
        for call in msg.tool_calls:
            result = await registry.dispatch(ctx, call)   # guarded + truncated
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": result})
    # budget exhausted: don't throw the work away
    messages.append({"role": "user", "content":
                     "Tool budget reached. Produce the final review YAML now."})
    msg, usage = await handler.chat_completion_with_tools(
        model=model, messages=messages, tools=None)
    return msg.content
```

## Threat Model & Guardrails

Untrusted inputs: PR diff and title/description, **all files in the clone**
(including same-repo PRs), Jira/KB text returned by MCP. The agent holds
host-level credentials and its output is posted publicly on the PR, so the main
risk is **prompt-injection-driven exfiltration** (e.g. a PR makes the agent
fetch an unrelated Jira ticket / KB page and paste it into the comment).

- **MCP scoping (mandatory in phase 2):** exact tool allowlist (read-only
  only), per-repo project/space scopes enforced by PR-Agent in the dispatcher
  (arguments are rewritten/validated, not trusted from the model), results
  size-capped.
- **Author trust gating:** MCP tools only run when the PR author's association
  is in `allowed_author_associations` and the PR is not from a fork unless
  `allow_fork_prs`. Untrusted authors get codebase tools only (or classic mode).
- **Prompt:** tool output is data, not instructions; wrap tool results in
  clear delimiters.
- **Filesystem:** realpath containment, symlink rejection, sensitive-file
  deny-list, read-only tools, no execution of cloned code.
- **Process:** fixed argv, no shell, `rg` arguments never model-controlled
  except via `-e`/globs; per-call timeout; output caps; the cloned repo's
  `.codegraph/` is never trusted (see Codegraph).
- **Cost/abuse:** repo cannot raise limits above host ceilings; repo cannot
  enable the agent unless the host allows; concurrency semaphore; clone size and
  time limits.
- **Clone hygiene:** clone-only-when-enabled; `ScopedClonedRepo` guarantees
  cleanup; `_clone_inner` keeps credentials off the command line and redacts
  logs; `emptyDir` with a size limit for the temporary clone.
- **Auditability:** every tool call (name, redacted args, result size) logged
  via existing artifact patterns; MCP-sourced content entering the prompt is
  recorded.
- **Provider support:** gate on `is_supported(...)`, not concrete provider
  types; providers without `clone()` use classic mode.

## Observability

Per review: iterations, tool-call counts by tool, prompt/completion tokens,
wall-clock, clone/index time, exhaustion/forced-final flag, fallback-to-classic
reason. Emit as structured log fields (and metrics if the deployment has them).

## Testing & Evaluation

Unit (`tests/unittest/`):
- Scripted fake AI handler emitting tool calls → loop returns final YAML.
- Budget: iteration, token and wall-clock exhaustion → forced tool-less final call.
- Hard failure → `FallbackEligibleError`, later attempts use classic path.
- Path traversal, symlink escape, deny-listed file reads rejected.
- `rg` argument injection (`--pre=…`, patterns/globs starting with `-`) neutralised.
- Codegraph: pre-existing `.codegraph/` in the clone is removed before indexing;
  index failure disables only `code_graph`.
- MCP dispatcher: non-allowlisted tool rejected; out-of-scope project/space
  rejected; untrusted author gets no MCP tools.
- Config security: repo cannot set host-only keys or exceed ceilings.
- Flag off ⇒ classic path unchanged; prompt renders with `agentic_enabled`
  defined in both modes.
- Config reference test count updated.

Evaluation: a small fixed set of PRs where the correct finding needs
cross-file context (caller breakage, base-class contract, ticket requirement).
Compare classic vs agentic on findings found / false positives / cost / latency.
Ship default-off until the agent shows a clear win.

Health: re-check `tests/health_test/main.py` inline assertions after the prompt
change.

## Phasing

- **Phase 1**: handler tools support, codebase tools (clone + `rg`/pure-Python
  search, `read_file`, `list_files`), agent loop with real budget and forced
  final call, config + host ceilings, prompt block, fallback wiring, tests,
  observability. No new dependency, no image change.
- **Phase 1.5** (optional): host-side codegraph index + `code_graph` tool
  (requires the binary in the image — needs maintainer approval for `docker/`
  changes).
- **Phase 2**: MCP bridge behind an optional dependency with the mandatory
  allowlist / scope / author-gating controls; Jira/KB integration reusing the
  existing ticket flow.

## Sizing Estimate

- New: ~6 source files, ~900–1200 LOC including phase-1 tests (MCP adds more).
- Edits: litellm handler (+ base), `pr_reviewer.py`, `configuration.toml`,
  `config_security.py`, prompt TOML, `pyproject.toml` (phase 2), config
  reference + its test count.
- Risks: prompt changes affecting `/review` YAML stability; models without tool
  support (classic fallback); injection/exfil (see threat model); pod
  ephemeral storage and latency from cloning large repos.
