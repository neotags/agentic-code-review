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
2. A model (`agentic_review.model`, or `config.model`) calls read-only tools: `code_search` (ripgrep),
   `read_file` and `list_files`. Tools run without a shell, with a scrubbed environment, inside the clone only;
   symlinks and secret-looking files (`.env*`, `*.pem`, `*.key`, ...) are refused.
3. Its Markdown notes must cite `path:line` for every fact. PR-Agent drops any note line whose location does not
   exist in the clone, then caps the notes at `context_max_tokens`. The explorer transcript is discarded.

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

`code_search` needs the `rg` binary on `PATH`; without it the tool is not offered. The checkout and the model calls
add latency before the review call, and the review still has to finish within the server's worker timeout.

### Docker images

The `github_app_agentic` and `gitlab_webhook_agentic` targets of `docker/Dockerfile` are the `github_app` and
`gitlab_webhook` images plus [ripgrep](https://github.com/BurntSushi/ripgrep) and
[codegraph](https://github.com/colbymchenry/codegraph) under `/opt/agentic/bin`, with codegraph telemetry turned off.
Both are official release builds for `linux/amd64` and `linux/arm64`, pinned by version and SHA-256. codegraph adds
about 300 MB, so the default images do not include them.

```bash
docker build -f docker/Dockerfile --target github_app_agentic -t pr-agent:github_app_agentic .
```

Clones are written to the system temporary directory, so give the container a size-limited volume there (for
example a Kubernetes `emptyDir` with `sizeLimit` mounted at `/tmp`).

## How the block is used

- Files are kept or dropped whole, never cut part-way, and explorer notes are cut at a line boundary. For each model
  attempt the block is fitted again to 25% of that model's prompt budget (which honours `config.max_model_tokens`).
- If the prompt still does not fit, the block is dropped for that attempt and the review runs on the diff alone.
- The content is written by the PR author or derived from it, so it goes in the user prompt as untrusted data
  inside unpredictable boundary markers, like commit messages.

The block shares the prompt budget with the diff. On a PR close to the budget, enabling it can leave more files in
the "not reviewed" list, and in chunked reviews every chunk carries the whole block.

## Configuration

| Key | Who may set it | Meaning |
| --- | --- | --- |
| `enabled` | host; a repository only if the host sets `allow_repo_enable` | Turns the block on. A PR comment cannot set it. |
| `allow_repo_enable` | host | Lets a repository's `.pr_agent.toml` set `enabled`. |
| `producer` | host | `changed_files` or `explore`. |
| `context_max_tokens` | host | Token cap for the block. |
| `max_iterations`, `max_total_tokens`, `max_wall_clock_sec` | host; a repository may lower them | Explorer limits. |
| every other key | host | Explorer model, tools, clone limits, concurrency, caps and author policy. |

All keys are listed in the [configuration reference](../usage-guide/configuration_reference.md).
