"""Parsed ``[agentic_review]`` settings. Every value may arrive as TOML, a string or an env-parsed scalar."""

import json
from dataclasses import dataclass

from pr_agent.algo.agentic.cli_tools import load_cli_tool_specs
from pr_agent.config_loader import get_settings

PRODUCER_CHANGED_FILES = "changed_files"
PRODUCER_EXPLORE = "explore"
EXPLORER_TOOLS = ("code_search", "read_file", "list_files", "codegraph_explore", "codegraph_callers",
                  "codegraph_impact")
DEFAULT_ASSOCIATIONS = ("OWNER", "MEMBER", "COLLABORATOR")


def _positive_int(value, default: int) -> int:
    try:
        value = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return value if value > 0 else default


def _bool(value, name: str) -> bool:
    from pr_agent.algo.setting_utils import _as_bool_setting

    return _as_bool_setting(value, default=False, setting_name=f"agentic_review.{name}")


def _string_list(value, default) -> tuple[str, ...]:
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                value = json.loads(text)
            except ValueError:
                value = text.strip("[]").split(",")
        else:
            value = text.split(",")
    if not isinstance(value, (list, tuple)):
        return tuple(default)
    return tuple(str(item).strip().strip("'\"") for item in value if str(item).strip().strip("'\""))


@dataclass(frozen=True)
class AgenticSettings:
    producer: str
    model: str
    tool_calling: str
    context_max_tokens: int
    max_iterations: int
    max_total_tokens: int
    max_wall_clock_sec: int
    tool_output_max_tokens: int
    clone_timeout_sec: int
    clone_max_size_mb: int
    index_timeout_sec: int
    index_max_files: int
    max_concurrent_runs: int
    tools_enabled: tuple[str, ...]
    allow_fork_prs: bool
    allowed_author_associations: tuple[str, ...]
    cli_tools: tuple = ()
    extra_path: tuple[str, ...] = ()


def load_settings() -> AgenticSettings:
    settings = get_settings()
    enabled_tools = _string_list(settings.agentic_review.get("tools_enabled"), EXPLORER_TOOLS)
    associations = _string_list(settings.agentic_review.get("allowed_author_associations"), DEFAULT_ASSOCIATIONS)
    # Repository values for these three limits may lower them but never exceed the host caps.
    max_iterations = min(_positive_int(settings.agentic_review.get("max_iterations"), 8),
                         _positive_int(settings.agentic_review.get("max_iterations_cap"), 12))
    max_total_tokens = min(_positive_int(settings.agentic_review.get("max_total_tokens"), 120000),
                           _positive_int(settings.agentic_review.get("max_total_tokens_cap"), 250000))
    max_wall_clock_sec = min(_positive_int(settings.agentic_review.get("max_wall_clock_sec"), 180),
                             _positive_int(settings.agentic_review.get("max_wall_clock_sec_cap"), 200))
    cli_tools = load_cli_tool_specs(settings.agentic_review.get("cli_tools"),
                                    str(settings.agentic_review.get("cli_tools_file") or "").strip(),
                                    set(EXPLORER_TOOLS))
    return AgenticSettings(
        producer=str(settings.agentic_review.get("producer") or PRODUCER_CHANGED_FILES).strip().lower(),
        model=str(settings.agentic_review.get("model") or "").strip(),
        tool_calling=str(settings.agentic_review.get("tool_calling") or "auto").strip().lower(),
        context_max_tokens=_positive_int(settings.agentic_review.get("context_max_tokens"), 12000),
        max_iterations=max_iterations,
        max_total_tokens=max_total_tokens,
        max_wall_clock_sec=max_wall_clock_sec,
        tool_output_max_tokens=_positive_int(settings.agentic_review.get("tool_output_max_tokens"), 3000),
        clone_timeout_sec=_positive_int(settings.agentic_review.get("clone_timeout_sec"), 120),
        clone_max_size_mb=_positive_int(settings.agentic_review.get("clone_max_size_mb"), 500),
        index_timeout_sec=_positive_int(settings.agentic_review.get("index_timeout_sec"), 60),
        index_max_files=_positive_int(settings.agentic_review.get("index_max_files"), 20000),
        max_concurrent_runs=_positive_int(settings.agentic_review.get("max_concurrent_runs"), 1),
        tools_enabled=tuple(tool for tool in enabled_tools if tool in EXPLORER_TOOLS),
        allow_fork_prs=_bool(settings.agentic_review.get("allow_fork_prs"), "allow_fork_prs"),
        allowed_author_associations=tuple(item.upper() for item in associations),
        cli_tools=cli_tools,
        extra_path=_string_list(settings.agentic_review.get("extra_path"), ()),
    )
