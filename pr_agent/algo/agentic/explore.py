"""Phase 1 producer: clone the PR head, let a tool-calling explorer gather facts, return verified notes.

``build_explore_context`` returns ``None`` when the run is gated out (the caller then falls back to the
changed-files producer), ``""`` when exploration was attempted and failed (fail-open: the review runs without it),
or the notes block.
"""

import asyncio
import time

from jinja2 import StrictUndefined
from jinja2.sandbox import SandboxedEnvironment

from pr_agent.algo.agentic.codegraph import IndexUnavailable, build_index, dependents_seed
from pr_agent.algo.agentic.loop import Budget, explore
from pr_agent.algo.agentic.notes import verify_citations
from pr_agent.algo.agentic.settings import AgenticSettings
from pr_agent.algo.agentic.tools import CODEGRAPH_TOOLS, ToolContext, ToolRegistry
from pr_agent.algo.agentic.workspace import get_agentic_run
from pr_agent.algo.artifacts import prompt_boundary_markers
from pr_agent.algo.review_rules import render_review_rules
from pr_agent.algo.token_budget import clip_tokens
from pr_agent.algo.types import EDIT_TYPE
from pr_agent.config_loader import get_settings
from pr_agent.log import get_logger

SEMAPHORE_WAIT_SEC = 5
DIFF_MAX_TOKENS = 8000
DESCRIPTION_MAX_TOKENS = 1500
NOTES_HEADER = "Notes from a read-only exploration of the repository at the PR head:"
# Leave room after exploration for the review call itself inside the webhook worker's timeout.
CLONE_SHARE_OF_DEADLINE = 0.5
# The index may use at most this share of the time left after the clone; the rest is for the explorer's turns.
INDEX_SHARE_OF_REMAINING = 0.5

_semaphores: dict = {}


def _semaphore(size: int) -> asyncio.Semaphore:
    """One host-wide limiter per event loop (a webhook worker runs one loop)."""
    loop = asyncio.get_running_loop()
    key = (id(loop), size)
    semaphore = _semaphores.get(key)
    if semaphore is None:
        semaphore = _semaphores[key] = asyncio.Semaphore(size)
    return semaphore


async def gate_reason(reviewer, settings: AgenticSettings, model: str) -> str | None:
    """Return why phase 1 must not run for this PR, or ``None`` when every gate passes."""
    provider = reviewer.git_provider
    if not getattr(provider, "supports_agentic_clone", lambda: False)():
        return "provider"
    handler = getattr(reviewer, "ai_handler", None)
    if handler is None or not handler.supports_tools(model, settings.tool_calling):
        return "tool_calling"
    if not settings.tools_enabled and not settings.cli_tools:
        return "no_tools"
    # GitLab answers this with a members API call, so keep it off the webhook event loop.
    association, is_fork = await asyncio.to_thread(provider.get_agentic_author_trust)
    # Unknown counts as untrusted: phase 1 can spend up to max_total_tokens and a clone per webhook.
    if is_fork is not False and not settings.allow_fork_prs:
        return "fork"
    allowed = settings.allowed_author_associations
    if "*" not in allowed and (association or "").upper() not in allowed:
        return "author"
    return None


def _changed_files_text(files) -> str:
    rows = []
    for file in files:
        kind = getattr(getattr(file, "edit_type", None), "name", "UNKNOWN").lower()
        rows.append(f"- {file.filename} ({kind}, +{max(file.num_plus_lines, 0)}/-{max(file.num_minus_lines, 0)})")
    return "\n".join(rows)


def _diff_text(files) -> str:
    patches = [f"## File: {file.filename}\n{file.patch}" for file in files
               if file.patch and file.edit_type != EDIT_TYPE.DELETED]
    return clip_tokens("\n\n".join(patches), DIFF_MAX_TOKENS)


def render_prompts(reviewer, files, settings: AgenticSettings, seed: str = "",
                   codegraph: bool = False, index_tools: tuple[str, ...] | None = None,
                   external_tools: tuple[str, ...] = ()) -> tuple[str, str]:
    # The prompt names only the index tools that are registered; without a list, all of them count as offered.
    offered = tuple(index_tools) if index_tools is not None else (CODEGRAPH_TOOLS if codegraph else ())
    prompts = get_settings().agentic_review_prompt
    reviewer_vars = getattr(reviewer, "vars", {}) or {}
    variables = {
        "title": reviewer_vars.get("title") or "",
        "description": clip_tokens(reviewer_vars.get("description") or "", DESCRIPTION_MAX_TOKENS),
        "changed_files": _changed_files_text(files),
        "diff": _diff_text(files),
        "seed": seed,
        "review_rules": render_review_rules(
            getattr(reviewer, "_review_rules", None) or [], [file.filename for file in files]),
        "codegraph": codegraph,
        "index_tools": ", ".join(offered),
        "has_callers": "codegraph_callers" in offered,
        "has_impact": "codegraph_impact" in offered,
        "has_explore": "codegraph_explore" in offered,
        "external_tools": ", ".join(external_tools),
        # Roughly 1.3 tokens per word, leaving headroom under the context cap.
        "max_note_words": max(100, settings.context_max_tokens // 2),
    }
    for name in ("title", "description", "diff"):
        variables[f"{name}_begin"], variables[f"{name}_end"] = prompt_boundary_markers(f"PR_{name.upper()}")
    environment = SandboxedEnvironment(undefined=StrictUndefined)
    return (environment.from_string(prompts.system).render(variables),
            environment.from_string(prompts.user).render(variables))


async def _show_progress(reviewer) -> None:
    from pr_agent.commands.progress_comment import edit_comment_safely, supports_editable_progress_comment

    comment = getattr(reviewer, "_progress_response", None)
    provider = reviewer.git_provider
    if comment is None or not supports_editable_progress_comment(provider):
        return
    body = reviewer._review_progress_body("gathering codebase context")
    await asyncio.to_thread(edit_comment_safely, provider, comment, body, label="review progress")


async def build_explore_context(reviewer, files, settings: AgenticSettings) -> str | None:
    model = settings.model or get_settings().config.model
    reason = await gate_reason(reviewer, settings, model)
    if reason is not None:
        get_logger().info(f"agentic_review: explore skipped ({reason})", artifact={"outcome": f"skipped:{reason}"})
        return None
    run = get_agentic_run(reviewer)
    async with run.lock:
        if run.notes is not None:  # explored already in this PR run (per-commit mode or a re-entry)
            return run.notes
        semaphore = _semaphore(settings.max_concurrent_runs)
        try:
            await asyncio.wait_for(semaphore.acquire(), SEMAPHORE_WAIT_SEC)
        except TimeoutError:
            get_logger().info("agentic_review: explore skipped (busy)", artifact={"outcome": "skipped:busy"})
            return None
        started = time.monotonic()
        stats = {"producer": "explore", "outcome": "ok"}
        try:
            run.notes = await asyncio.wait_for(
                _explore(reviewer, run, files, settings, model, started, stats), settings.max_wall_clock_sec)
        except TimeoutError:
            stats["outcome"] = "failed:deadline"
            run.notes = ""
        except Exception as e:
            stats.setdefault("failed_stage", "explore")
            stats["outcome"] = f"failed:{stats['failed_stage']}"
            get_logger().warning(f"agentic_review: exploration failed: {type(e).__name__}: {e}")
            run.notes = ""
        finally:
            semaphore.release()
            stats["wall_clock_sec"] = round(time.monotonic() - started, 1)
            get_logger().info("agentic_review: explore finished", artifact=stats)
        return run.notes


async def _index(ctx: ToolContext, settings: AgenticSettings, deadline: float, stats: dict) -> bool:
    """Build the codegraph index when a codegraph tool is enabled; on any failure the run goes on without them."""
    if not any(name in settings.tools_enabled for name in CODEGRAPH_TOOLS):
        return False
    started = time.monotonic()
    timeout = min(settings.index_timeout_sec, (deadline - started) * INDEX_SHARE_OF_REMAINING)
    try:
        await build_index(ctx.repo_dir, ctx.home, timeout, settings.index_max_files)
        stats["index"] = "ok"
    except IndexUnavailable as e:
        stats["index"] = f"skipped:{e}"
    except Exception as e:
        stats["index"] = "failed"
        get_logger().warning(f"agentic_review: codegraph index failed: {type(e).__name__}")
    stats["index_sec"] = round(time.monotonic() - started, 1)
    return stats["index"] == "ok"


async def _explore(reviewer, run, files, settings: AgenticSettings, model: str, started: float, stats: dict) -> str:
    deadline = started + settings.max_wall_clock_sec
    await _show_progress(reviewer)
    stats["failed_stage"] = "clone"
    clone_timeout = min(settings.clone_timeout_sec, settings.max_wall_clock_sec * CLONE_SHARE_OF_DEADLINE)
    if not await run.ensure_clone(reviewer.git_provider, clone_timeout, settings.clone_max_size_mb):
        raise RuntimeError("clone failed")
    stats["clone_sec"] = round(time.monotonic() - started, 1)
    stats["failed_stage"] = "explore"
    ctx = ToolContext(run.repo_dir, run.home, settings.tool_output_max_tokens)
    index_ready = await _index(ctx, settings, deadline, stats)
    registry = ToolRegistry.build(ctx, settings.tools_enabled, index_ready=index_ready,
                                  cli_tools=settings.cli_tools, extra_path=settings.extra_path)
    if not registry.tools:
        raise RuntimeError("no explorer tool is available")
    seed = await dependents_seed(ctx, files) if index_ready else ""
    stats.update({"seed_files": len(seed.splitlines()), "seed_chars": len(seed)})
    system, user = render_prompts(reviewer, files, settings, seed=seed,
                                  codegraph=any(name in registry.tools for name in CODEGRAPH_TOOLS),
                                  index_tools=tuple(name for name in CODEGRAPH_TOOLS if name in registry.tools),
                                  external_tools=tuple(name for name, tool in registry.tools.items() if tool.external))
    budget = Budget(settings.max_iterations, settings.max_total_tokens, deadline)
    result = await explore(reviewer.ai_handler, model, system, user, registry, budget)
    stats.pop("failed_stage", None)
    notes, dropped = verify_citations(result.notes or "", run.repo_dir, registry.sources)
    stats.update({
        "iterations": budget.iterations, "prompt_tokens": budget.prompt_tokens,
        "completion_tokens": budget.completion_tokens, "tool_calls": result.tool_calls,
        "citations_dropped": dropped, "tool_log": registry.log,
    })
    if not notes:
        return ""
    return clip_tokens(f"{NOTES_HEADER}\n\n{notes}", settings.context_max_tokens, delete_last_line=True)
