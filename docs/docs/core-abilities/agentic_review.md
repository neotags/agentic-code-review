---
title: "Agentic review context"
sidebar_position: 8
---

`/review` normally sees the PR metadata, the budgeted diff and the repository instruction files. With
`agentic_review.enabled`, it also receives an `agent_context` block of codebase context, so the model can judge a
change against the code around it and not only against its hunks. The block comes from one of two producers:

- `changed_files`: the full head content of the changed files. No clone, no extra model calls.
- `explore`: a clone of the PR head and a read-only, tool-calling explorer that looks up callers, contracts and
  tests of the changed code and writes cited notes for the reviewer.

`/improve` runs `/review`, so it gets the same block. When an automatic command list names both, they
run as one review, which explores once.

The block is additive and fail-open. When the feature is off the prompt is unchanged. If building the block fails,
or no changed file qualifies, the review runs on the diff alone.

## `changed_files`

- Changed files whose full head content is available, smallest first, until `context_max_tokens` is reached.
- Not included: deleted files, newly added files (their patch already shows everything), files the provider could
  not read completely, and files excluded by the language and `ignore` filters.

The content comes from the diff files the review has already fetched, so it makes no extra provider API calls. It
does not find callers or dependents in other files.

## `explore`

The explorer runs once per review, before the review call:

1. PR-Agent checks out the PR head in a temporary directory: a shallow, blob-filtered clone of the base repository,
   then the head commit (or the hosted PR ref, so fork PRs need no fork credentials). The token is sent as an HTTP
   header through the environment, never on a command line or in `.git/config`.
2. If a codegraph tool is enabled and the `codegraph` binary is on `PATH`, PR-Agent indexes the clone with
   [codegraph](https://github.com/colbymchenry/codegraph). Any `.codegraph/` directory in the checkout is deleted
   first, and so are secret-looking files and every symlink (codegraph would index a link's target), so they never
   reach the index. For each changed file it then asks the index
   which other files depend on it, and adds that list to the explorer's first message. No model call is made for
   this.
3. A model (`agentic_review.model`, or `config.model`) calls read-only tools:
   - `code_search` (ripgrep, including hidden and git-ignored files), `read_file` and `list_files`;
   - when the index was built, also `codegraph_explore` (the relevant symbols' source, callers and tests in one
     call), `codegraph_callers` and `codegraph_impact`.

   Tools run without a shell, with a scrubbed environment, inside the clone only. Symlinks and secret-looking files
   (`.env*`, `*.pem`, `*.key`, ...) are refused, and so is the index directory.
4. Its Markdown notes must cite `path:line` for every fact. PR-Agent drops any note line whose location does not
   exist in the clone (files without an extension, such as `Makefile:40`, are checked too) and any bullet that cites
   no location, then caps the notes at `context_max_tokens`. The explorer transcript is discarded. Notes written
   without a single tool call (for example when the clone and index used up the time) are dropped too.

Codegraph is optional. The index is skipped in four cases: the binary is missing, the checkout has more than
`index_max_files` tracked files, the index build fails, or it runs past its time limit. That limit is
`index_timeout_sec`, but never more than half of the run's time left after the clone. When the index is skipped, the
run goes on with the other tools.

It only runs when all of these hold, and otherwise the review uses `changed_files`:

- the provider is GitHub or GitLab;
- the model supports native tool calling (`tool_calling = "auto"` asks LiteLLM; set `"on"` for a gateway model
  LiteLLM does not know);
- the PR author's association is in `allowed_author_associations` and the PR is not from a fork, unless
  `allow_fork_prs` is set (on GitLab, Owner maps to `OWNER`, Developer and Maintainer to `MEMBER`);
- fewer than `max_concurrent_runs` explorations are already running in the worker.

If the clone, a model call or a tool setup fails, or `max_wall_clock_sec` passes, the block is empty and the review
runs diff-only. `max_iterations`, `max_total_tokens` and `max_wall_clock_sec` bound one run; a repository may lower
them, never above the host's `*_cap` values. In per-commit review the PR is explored once and the notes are reused
for every commit.

`code_search` needs the `rg` binary on `PATH`, and the codegraph tools need `codegraph`. A tool whose binary is
missing is not offered. The checkout and the model calls
add latency before the review call, and the review still has to finish within the server's worker timeout.

### External context tools (Jira, knowledge base)

The host can give the explorer read-only CLI commands, for example a Jira CLI to read the ticket behind a PR or a
knowledge-base CLI to look up domain knowledge and design decisions. Each tool is a fixed command template; the
model only fills in validated parameters. Define them in `agentic_review.cli_tools` or in a TOML file named by
`cli_tools_file` (for example a mounted ConfigMap). A repository's `.pr_agent.toml` and `REVIEW.md` cannot define or
grant tools.

```toml
[jira_issue]
description = "Fetch a Jira issue (summary, description, acceptance criteria) by key"
argv = ["jira", "issue", "view", "{key}", "--plain"]
params = { key = { pattern = '^(AIC|SRE)-\d+$', description = "Jira issue key, for example AIC-123" } }
env = ["JIRA_API_TOKEN"]                         # pod variables passed to this command only
env_static = { JIRA_CONFIG_FILE = "/etc/agentic/jira.yml" }
timeout_sec = 20

[kb_search]
description = "Search the internal knowledge base for domain knowledge and design decisions"
argv = ["onyx-cli", "search", "--", "{query}"]
params = { query = { max_chars = 300 } }
env = ["ONYX_API_KEY"]
```

- **No shell, no flags from the model.** The command runs from `argv` with each `{param}` substituted as its own
  element. A value must match `pattern` (a full match, so the pattern can limit which Jira projects are readable),
  fit `max_chars`, and, as a whole element, not start with `-`.
- **Scrubbed environment.** The command runs in the run's scratch directory, not the clone, with only the variables
  in `env` and `env_static`, plus `PATH` and the CA bundle. `extra_path` lists directories searched first for the
  command, for example binaries copied in by an initContainer. A tool whose command is missing is not offered.
- **Same gates and limits** as the built-in tools: only for PRs that pass the author and fork policy, output cut at
  `tool_output_max_tokens`, and every call is audit-logged by tool name and argument names.
- **Citations.** A fact from one of these tools is cited as `[source: <tool> <id>]`. The note is kept only if `<id>`
  appeared in that tool's output during the run, as a whole token (`AIC-7` does not match `AIC-70`); otherwise it is dropped like a bad `path:line`.
- **Using them per project.** The maintainers' `REVIEW.md` rules reach the explorer, so a repository can say when to
  use a tool, for example "if the MR mentions a Jira key, read it with `jira_issue` and check the change against its
  acceptance criteria". Give the tools read-only credentials: tool output is untrusted data and a crafted PR may try
  to steer which items the explorer reads.

### Docker images

The `github_app` and `gitlab_webhook` targets of `docker/Dockerfile` include
[ripgrep](https://github.com/BurntSushi/ripgrep) and [codegraph](https://github.com/colbymchenry/codegraph) under
`/opt/agentic/bin`, with codegraph telemetry turned off. Both are official release builds for `linux/amd64` and
`linux/arm64`, pinned by version and SHA-256. codegraph adds about 300 MB to these two images. The other service
images do not include the tools, because the explorer runs only on GitHub and GitLab. The tools stay idle unless
`agentic_review.enabled` is on.

```bash
docker build -f docker/Dockerfile --target github_app -t pr-agent:github_app .
```

Clones are written to the system temporary directory, so give the container a size-limited volume there (for
example a Kubernetes `emptyDir` with `sizeLimit` mounted at `/tmp`).

Indexing uses as much memory as it can get, and the container's memory limit is the only ceiling. Here is how it
behaved on Linux arm64 with 4 CPUs, indexing a repository of about 1,500 files:

| Container memory limit | Peak memory of the indexer | Time |
| --- | --- | --- |
| none | about 1.3 GB | 10 s |
| 700 MB | about 600 MB | 15 s |
| 400 MB | thrashes without finishing | stopped after 10 minutes |

Size the container for `max_concurrent_runs` indexers on top of the workers. Below the indexer's working set it
thrashes rather than failing, and `index_timeout_sec` is what stops it.

## How the block is used

- **The diff comes first.** The diff is packed as if the block did not exist, so enabling the feature never moves a
  file into the "not reviewed" list. The block only gets the room each review call leaves after the diff and its
  file notices.
- **Caps:** the block is capped at `context_max_tokens` and at 25% of each model's prompt budget (which honours
  `config.max_model_tokens`). Both caps are applied again for every model attempt.
- **Chunked reviews:** with `changed_files`, each chunk only carries the files whose patch is in that chunk. Explorer
  notes cover the whole PR, so every chunk gets them, as far as its room allows.
- **Clipping:** files are kept or dropped whole, never cut part-way, and explorer notes are cut at a line boundary.
  If no room is left, the call runs on the diff alone.
- **Untrusted data:** the content is written by the PR author or derived from it, so it goes in the user prompt as
  untrusted data inside unpredictable boundary markers, like commit messages.

## Configuration

| Key | Who may set it | Meaning |
| --- | --- | --- |
| `enabled` | host; a repository only if the host sets `allow_repo_enable` | Turns the block on. A PR comment cannot set it. |
| `allow_repo_enable` | host | Lets a repository's `.pr_agent.toml` set `enabled`. |
| `producer` | host | `changed_files` or `explore`. |
| `context_max_tokens` | host | Token cap for the block. |
| `max_iterations`, `max_total_tokens`, `max_wall_clock_sec` | host; a repository may lower them | Explorer limits. |
| every other key | host | Explorer model, tools, clone and index limits, concurrency, caps and author policy. |

All keys are listed in the [configuration reference](../usage-guide/configuration_reference.md).
