---
title: "Agentic review context"
sidebar_position: 8
---

`/review` normally sees the PR metadata, the budgeted diff and the repository instruction files. With
`agentic_review.enabled`, it also receives an `agent_context` block: the full head content of the changed files,
line-numbered, so the model can judge a change against the rest of each file and not only against its hunks.

The block is additive and fail-open. When the feature is off the prompt is unchanged. If building the block fails,
or no changed file qualifies, the review runs on the diff alone.

## What goes into the block

- Changed files whose full head content is available, smallest first, until `context_max_tokens` is reached.
- Not included: deleted files, newly added files (their patch already shows everything), files the provider could
  not read completely, and files excluded by the language and `ignore` filters.
- Files are kept or dropped whole, never cut part-way. For each model attempt the block is fitted again to 25% of
  that model's prompt budget (which honours `config.max_model_tokens`), so a fallback model with a smaller window is
  not overrun.
- If the prompt still does not fit, the block is dropped for that attempt and the review runs on the diff alone.
- The file content is written by the PR author, so it goes in the user prompt as untrusted data inside unpredictable
  boundary markers, like commit messages.

The content comes from the diff files the review has already fetched, so it makes no extra provider API calls. It
does not find callers or dependents in other files.

The block shares the prompt budget with the diff. On a PR close to the budget, enabling it can leave more files in
the "not reviewed" list, and in chunked reviews every chunk carries the whole block.

## Configuration

| Key | Who may set it | Meaning |
| --- | --- | --- |
| `enabled` | host; a repository only if the host sets `allow_repo_enable` | Turns the block on. A PR comment cannot set it. |
| `allow_repo_enable` | host | Lets a repository's `.pr_agent.toml` set `enabled`. |
| `producer` | host | Context producer. Only `changed_files` exists today. |
| `context_max_tokens` | host | Token cap for the block. |

All keys are listed in the [configuration reference](../usage-guide/configuration_reference.md).
