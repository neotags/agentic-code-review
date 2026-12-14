"""Host-defined CLI tools for the explorer (Jira, knowledge base, ...).

The host declares each tool as a fixed command template; the model only supplies validated parameter values. The
command is run without a shell, in the run's scratch directory (never the PR clone), with a scrubbed environment that
holds only the variables the tool names, a timeout and an output cap. Repository files cannot define or grant these
tools: they come from the host-only ``agentic_review.cli_tools`` / ``cli_tools_file`` settings.
"""

import json
import os
import re
import shutil
import tomllib
from dataclasses import dataclass, field

from pr_agent.algo.agentic.sandbox import _SSL_PASSTHROUGH, CommandFailed, child_env, run_command_with_stderr
from pr_agent.algo.user_regex import USER_REGEX_TIMEOUT_SECONDS, compile_user_regex
from pr_agent.log import get_logger

TOOL_NAME = re.compile(r"[a-z][a-z0-9_]{0,39}")
PARAM_NAME = re.compile(r"[a-z][a-z0-9_]{0,29}")
PLACEHOLDER = re.compile(r"\{([a-z][a-z0-9_]{0,29})\}")
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,99}")
DEFAULT_PARAM_MAX_CHARS = 300
MAX_PARAM_CHARS = 2000
DEFAULT_TIMEOUT_SEC = 20
MAX_TIMEOUT_SEC = 60
STDERR_MAX_BYTES = 1024
MAX_CLI_TOOLS = 20


class CliToolConfigError(ValueError):
    """A ``cli_tools`` entry is malformed; the entry is skipped."""


@dataclass(frozen=True)
class ParamSpec:
    description: str = ""
    pattern: object | None = None  # compiled by compile_user_regex; the value must fully match it, within a timeout
    max_chars: int = DEFAULT_PARAM_MAX_CHARS


@dataclass(frozen=True)
class CliToolSpec:
    name: str
    description: str
    argv: tuple[str, ...]
    params: dict = field(default_factory=dict)  # name -> ParamSpec
    env: tuple[str, ...] = ()  # pod environment variables passed through to this command only
    env_static: dict = field(default_factory=dict)  # fixed values, for example a config file path
    timeout_sec: int = DEFAULT_TIMEOUT_SEC


def _as_dict(value) -> dict:
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        try:
            value = json.loads(text)
        except ValueError:
            try:
                value = tomllib.loads(text)
            except tomllib.TOMLDecodeError:
                get_logger().warning("agentic_review: cli_tools is not valid JSON or TOML, ignored")
                return {}
    if hasattr(value, "to_dict"):  # a Dynaconf box
        value = value.to_dict()
    return dict(value) if isinstance(value, dict) else {}


def _string_tuple(value, what: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
        raise CliToolConfigError(f"{what} must be a list of strings")
    return tuple(value)


def _parse_param(name: str, raw) -> ParamSpec:
    if not PARAM_NAME.fullmatch(name):
        raise CliToolConfigError(f"parameter name {name!r} is invalid")
    if not isinstance(raw, dict) and not hasattr(raw, "to_dict"):
        raise CliToolConfigError(f"parameter {name} must be a table, for example {{ pattern = '...' }}")
    raw = _as_dict(raw)
    max_chars = raw.get("max_chars", DEFAULT_PARAM_MAX_CHARS)
    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or not 1 <= max_chars <= MAX_PARAM_CHARS:
        raise CliToolConfigError(f"parameter {name}: max_chars must be an integer in 1..{MAX_PARAM_CHARS}")
    pattern = raw.get("pattern")
    if "pattern" in raw and (not isinstance(pattern, str) or not pattern):
        raise CliToolConfigError(f"parameter {name}: pattern must be a non-empty string (omit it for no constraint)")
    try:
        compiled = compile_user_regex(pattern) if pattern else None
    except (re.error, TypeError) as e:
        raise CliToolConfigError(f"parameter {name}: invalid pattern") from e
    return ParamSpec(description=str(raw.get("description") or ""), pattern=compiled, max_chars=max_chars)


def parse_cli_tool(name: str, raw) -> CliToolSpec:
    if not TOOL_NAME.fullmatch(name):
        raise CliToolConfigError("name must match [a-z][a-z0-9_]{0,39}")
    raw = _as_dict(raw)
    description = raw.get("description")
    if not isinstance(description, str) or not description.strip():
        raise CliToolConfigError("description is required")
    argv = _string_tuple(raw.get("argv"), "argv")
    if not argv or not argv[0]:
        raise CliToolConfigError("argv must start with the command")
    if os.sep in argv[0] and not os.path.isabs(argv[0]):
        raise CliToolConfigError("a command path must be absolute, or a bare name found on PATH or extra_path")
    if PLACEHOLDER.search(argv[0]):
        raise CliToolConfigError("the command itself cannot be a placeholder")
    params = {pname: _parse_param(pname, praw) for pname, praw in _as_dict(raw.get("params")).items()}
    used = {match for element in argv for match in PLACEHOLDER.findall(element)}
    if used != set(params):
        raise CliToolConfigError(f"argv placeholders {sorted(used)} must match params {sorted(params)}")
    env = _string_tuple(raw.get("env", []), "env")
    if not all(ENV_NAME.fullmatch(item) for item in env):
        raise CliToolConfigError("env must list variable names")
    env_static = _as_dict(raw.get("env_static"))
    if not all(ENV_NAME.fullmatch(key) and isinstance(value, str) for key, value in env_static.items()):
        raise CliToolConfigError("env_static must map variable names to strings")
    timeout = raw.get("timeout_sec", DEFAULT_TIMEOUT_SEC)
    if not isinstance(timeout, int) or isinstance(timeout, bool) or not 1 <= timeout <= MAX_TIMEOUT_SEC:
        raise CliToolConfigError(f"timeout_sec must be an integer in 1..{MAX_TIMEOUT_SEC}")
    return CliToolSpec(name, description.strip(), argv, params, env, {k: str(v) for k, v in env_static.items()},
                       timeout)


def load_cli_tool_specs(inline, file_path: str, reserved: set) -> tuple[CliToolSpec, ...]:
    """Parse the host's ``cli_tools`` table and ``cli_tools_file``; a malformed entry is logged and skipped."""
    raw = _as_dict(inline)
    if file_path:
        try:
            with open(file_path, "rb") as handle:
                from_file = _as_dict(tomllib.load(handle))
            for name in raw.keys() & from_file.keys():
                get_logger().warning(f"agentic_review: cli tool {name!r} is in both cli_tools and cli_tools_file; "
                                     "the file wins")
            raw.update(from_file)
        except (OSError, tomllib.TOMLDecodeError) as e:
            get_logger().warning(f"agentic_review: cli_tools_file unreadable: {type(e).__name__}")
    specs = []
    for name, entry in raw.items():
        try:
            if name in reserved:
                raise CliToolConfigError("name collides with a built-in explorer tool")
            specs.append(parse_cli_tool(str(name), entry))
        except CliToolConfigError as e:
            get_logger().warning(f"agentic_review: cli tool {name!r} ignored: {e}")
    if len(specs) > MAX_CLI_TOOLS:
        get_logger().warning(f"agentic_review: only the first {MAX_CLI_TOOLS} cli tools are used")
    return tuple(specs[:MAX_CLI_TOOLS])


def search_path(extra_path: tuple[str, ...]) -> str:
    return os.pathsep.join([*extra_path, child_env("/")["PATH"]])


def resolve_binary(spec: CliToolSpec, extra_path: tuple[str, ...]) -> str | None:
    command = spec.argv[0]
    if os.sep in command:
        return command if os.path.isfile(command) and os.access(command, os.X_OK) else None
    return shutil.which(command, path=search_path(extra_path))


def _argv(spec: CliToolSpec, binary: str, args: dict, tool_error) -> list[str]:
    values = {}
    for name, param in spec.params.items():
        value = args.get(name)
        if not isinstance(value, str) or not value.strip() or "\x00" in value:
            raise tool_error(f"{name} must be a non-empty string")
        value = value.strip()
        if len(value) > param.max_chars:
            raise tool_error(f"{name} is longer than {param.max_chars} characters")
        try:
            matched = param.pattern is None or param.pattern.fullmatch(value, timeout=USER_REGEX_TIMEOUT_SECONDS)
        except TimeoutError:
            matched = False  # a backtracking pattern must not stall the event loop; the value counts as not matching
        if not matched:
            hint = f": {param.description}" if param.description else ""
            raise tool_error(f"{name} is not an accepted value{hint}")
        values[name] = value
    argv = [binary]
    for element in spec.argv[1:]:
        whole = PLACEHOLDER.fullmatch(element)
        if whole and values[whole.group(1)].startswith("-"):
            raise tool_error(f"{whole.group(1)} must not start with '-'")  # model text never becomes a flag
        argv.append(PLACEHOLDER.sub(lambda m: values[m.group(1)], element))
    return argv


def tool_environment(spec: CliToolSpec, home: str, extra_path: tuple[str, ...]) -> dict:
    env = child_env(home)
    env["PATH"] = search_path(extra_path)
    env.update({key: os.environ[key] for key in _SSL_PASSTHROUGH if key in os.environ})
    env.update({key: os.environ[key] for key in spec.env if key in os.environ})
    env.update(spec.env_static)
    return env


def _scrub(text: str, spec: CliToolSpec) -> str:
    """Mask the tool's secret values in text going back to the model (a CLI may echo them in an error)."""
    for key in spec.env:
        value = os.environ.get(key, "")
        if len(value) >= 4:
            text = text.replace(value, "***")
    return text


def make_handler(spec: CliToolSpec, binary: str, extra_path: tuple[str, ...], tool_error):
    """Build the tool handler; tool_error is tools.py's ToolError, passed in to avoid an import cycle."""

    async def handler(ctx, args: dict) -> str:
        argv = _argv(spec, binary, args, tool_error)
        try:
            returncode, output, stderr = await run_command_with_stderr(
                argv, cwd=ctx.home, env=tool_environment(spec, ctx.home, extra_path), timeout=spec.timeout_sec,
                max_bytes=ctx.output_max_tokens * 16, stderr_max_bytes=STDERR_MAX_BYTES)
        except CommandFailed as e:
            raise tool_error(str(e)) from e
        # A signal with stdout full is the kill at the output cap: the output is only cut short, not a failure.
        capped = returncode < 0 and len(output) >= ctx.output_max_tokens * 16
        if returncode != 0 and not capped:
            detail = _scrub(stderr.decode("utf-8", errors="replace").strip(), spec)
            raise tool_error(f"{spec.name} exited with status {returncode}" + (f": {detail}" if detail else ""))
        return output.decode("utf-8", errors="replace").strip() or "No results."

    return handler
