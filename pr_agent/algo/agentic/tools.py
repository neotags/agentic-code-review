"""Read-only explorer tools over the PR-head clone.

Every argument comes from a model reading PR-author-controlled text, so it is validated here: fixed argv (no
shell, model text only ever after ``-e``/``--glob`` or as a path), realpath containment, symlinks and secret-looking
paths rejected, outputs capped. A tool whose binary is missing is not registered.
"""

import fnmatch
import json
import os
import shutil
from dataclasses import dataclass, field

from pr_agent.algo.agentic.sandbox import CommandFailed, child_env, git_env, run_command
from pr_agent.algo.token_budget import clip_tokens
from pr_agent.log import get_logger

MAX_PATTERN_CHARS = 500
MAX_GLOB_CHARS = 200
MAX_GLOBS = 10
MAX_READ_LINES = 400
MAX_LIST_ENTRIES = 300
TOOL_TIMEOUT_SEC = 20
_DENIED_DIRS = {".git", ".codegraph"}
_DENIED_NAMES = (".env", ".env.*", "*.pem", "*.key", "id_rsa*", "id_ed25519*", ".secrets.toml", "*.p12", "*.pfx")


class ToolError(Exception):
    """A tool call was rejected or failed; the message is returned to the model."""


def is_denied(relpath: str) -> bool:
    parts = [part for part in relpath.replace("\\", "/").split("/") if part not in ("", ".")]
    if any(part in _DENIED_DIRS for part in parts):
        return True
    name = parts[-1] if parts else ""
    return any(fnmatch.fnmatchcase(name.lower(), pattern) for pattern in _DENIED_NAMES)


def resolve_repo_path(repo_dir: str, path) -> tuple[str, str]:
    """Return ``(relpath, abspath)`` for a model-supplied path, or raise ToolError."""
    if not isinstance(path, str) or not path.strip() or "\x00" in path or len(path) > 1024:
        raise ToolError("path must be a non-empty relative path")
    relpath = os.path.normpath(path.strip())
    if os.path.isabs(relpath) or relpath == ".." or relpath.startswith(".." + os.sep):
        raise ToolError("path must stay inside the repository")
    if is_denied(relpath):
        raise ToolError(f"reading {relpath} is not allowed")
    root = os.path.realpath(repo_dir)
    current = root
    for part in relpath.split(os.sep):
        current = os.path.join(current, part)
        if os.path.islink(current):
            raise ToolError(f"{relpath} goes through a symlink, which is not followed")
    resolved = os.path.realpath(current)
    if resolved != root and not resolved.startswith(root + os.sep):
        raise ToolError("path must stay inside the repository")
    return relpath, resolved


def _validated_text(value, name: str, max_chars: int) -> str:
    if not isinstance(value, str) or not value or len(value) > max_chars or "\x00" in value or "\n" in value:
        raise ToolError(f"{name} must be a single-line string of at most {max_chars} characters")
    return value


@dataclass
class ToolContext:
    repo_dir: str
    home: str
    output_max_tokens: int


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    handler: object
    required_binary: str | None = None

    def schema(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


async def code_search(ctx: ToolContext, args: dict) -> str:
    pattern = _validated_text(args.get("pattern"), "pattern", MAX_PATTERN_CHARS)
    globs = args.get("globs") or []
    if isinstance(globs, str):
        globs = [globs]
    if not isinstance(globs, list) or len(globs) > MAX_GLOBS:
        raise ToolError(f"globs must be a list of at most {MAX_GLOBS} strings")
    argv = [shutil.which("rg"), "--json", "--no-config", "-C", "2", "--max-count", "20",
            "--max-filesize", "1M", "--max-columns", "300", "-e", pattern]
    for glob in globs:
        argv += ["--glob", _validated_text(glob, "glob", MAX_GLOB_CHARS)]
    argv += ["--", "."]
    try:
        returncode, output = await run_command(
            argv, cwd=ctx.repo_dir, env=child_env(ctx.home), timeout=TOOL_TIMEOUT_SEC,
            max_bytes=ctx.output_max_tokens * 16)
    except CommandFailed as e:
        raise ToolError(str(e)) from e
    if returncode not in (0, 1):  # 1 = no match
        raise ToolError("search failed; check the pattern syntax (Rust regex)")
    lines = []
    for raw in output.splitlines():
        try:
            event = json.loads(raw)
        except ValueError:
            continue  # the last line may be cut by the output cap
        if event.get("type") not in ("match", "context"):
            continue
        data = event.get("data") or {}
        path = ((data.get("path") or {}).get("text") or "").removeprefix("./")
        if not path or is_denied(path):
            continue
        text = ((data.get("lines") or {}).get("text") or "").rstrip("\n")
        separator = ":" if event["type"] == "match" else "-"
        lines.append(f"{path}{separator}{data.get('line_number')}{separator} {text}")
    if not lines:
        return "No matches."
    return "\n".join(lines)


async def read_file(ctx: ToolContext, args: dict) -> str:
    relpath, abspath = resolve_repo_path(ctx.repo_dir, args.get("path"))
    if not os.path.isfile(abspath):
        raise ToolError(f"{relpath} is not a file in the repository")
    try:
        start = max(1, int(args.get("start_line") or 1))
        end = int(args.get("end_line") or start + MAX_READ_LINES - 1)
    except (TypeError, ValueError) as e:
        raise ToolError("start_line and end_line must be integers") from e
    end = min(max(end, start), start + MAX_READ_LINES - 1)
    with open(abspath, "rb") as handle:
        data = handle.read(4 * 1024 * 1024)
    if b"\x00" in data[:8192]:
        raise ToolError(f"{relpath} looks binary")
    lines = data.decode("utf-8", errors="replace").splitlines()
    if start > len(lines):
        return f"{relpath} has {len(lines)} lines."
    selected = lines[start - 1:end]
    width = len(str(start + len(selected) - 1))
    body = "\n".join(f"{number:>{width}}| {line}" for number, line in enumerate(selected, start))
    suffix = f"\n(lines {start}-{start + len(selected) - 1} of {len(lines)})"
    return f"{relpath}\n{body}{suffix}"


async def list_files(ctx: ToolContext, args: dict) -> str:
    glob = _validated_text(args.get("glob") or "*", "glob", MAX_GLOB_CHARS)
    try:
        returncode, output = await run_command(
            ["git", "ls-files", "-z"], cwd=ctx.repo_dir, env=git_env(ctx.home), timeout=TOOL_TIMEOUT_SEC,
            max_bytes=16 * 1024 * 1024)
    except CommandFailed as e:
        raise ToolError(str(e)) from e
    if returncode != 0:
        raise ToolError("listing files failed")
    paths = [p for p in output.decode("utf-8", errors="replace").split("\x00") if p and not is_denied(p)]
    matches = [p for p in paths if fnmatch.fnmatchcase(p, glob) or fnmatch.fnmatchcase(os.path.basename(p), glob)]
    shown = matches[:MAX_LIST_ENTRIES]
    more = f"\n... and {len(matches) - len(shown)} more" if len(matches) > len(shown) else ""
    return ("\n".join(shown) + more) if shown else "No files match."


ALL_TOOLS = (
    Tool("code_search",
         "Search the repository at the PR head with a Rust regex (ripgrep). Returns path:line: text matches with "
         "2 lines of context. Use it to find callers, definitions and other uses of changed symbols.",
         {"type": "object", "properties": {
             "pattern": {"type": "string", "description": "Rust regex, for example \\bparse_config\\("},
             "globs": {"type": "array", "items": {"type": "string"},
                       "description": "Optional file globs to include, for example [\"*.py\"]; prefix ! to exclude"},
         }, "required": ["pattern"]},
         code_search, required_binary="rg"),
    Tool("read_file",
         f"Read part of a repository file at the PR head, line-numbered, at most {MAX_READ_LINES} lines per call.",
         {"type": "object", "properties": {
             "path": {"type": "string", "description": "Path relative to the repository root"},
             "start_line": {"type": "integer"}, "end_line": {"type": "integer"},
         }, "required": ["path"]},
         read_file),
    Tool("list_files",
         f"List tracked repository files matching a glob (matched against the path and the file name), at most "
         f"{MAX_LIST_ENTRIES}.",
         {"type": "object", "properties": {"glob": {"type": "string", "description": "for example src/**/*.py"}},
          "required": ["glob"]},
         list_files, required_binary="git"),
)


@dataclass
class ToolRegistry:
    ctx: ToolContext
    tools: dict = field(default_factory=dict)
    log: list = field(default_factory=list)  # audit: tool name, argument keys, result size

    @classmethod
    def build(cls, ctx: ToolContext, enabled) -> "ToolRegistry":
        registry = cls(ctx)
        for tool in ALL_TOOLS:
            if tool.name not in enabled:
                continue
            if tool.required_binary and shutil.which(tool.required_binary) is None:
                get_logger().info(f"agentic_review: {tool.required_binary} not found, {tool.name} disabled")
                continue
            registry.tools[tool.name] = tool
        return registry

    def schemas(self) -> list[dict]:
        return [tool.schema() for tool in self.tools.values()]

    async def dispatch(self, call: dict) -> str:
        function = call.get("function") or {}
        name = function.get("name")
        tool = self.tools.get(name)
        entry = {"tool": name, "ok": False, "chars": 0}
        self.log.append(entry)
        if tool is None:
            return f"Error: unknown or disabled tool {name!r}. Available: {', '.join(self.tools)}"
        try:
            args = json.loads(function.get("arguments") or "{}")
            if not isinstance(args, dict):
                raise ValueError
        except ValueError:
            return "Error: arguments must be a JSON object"
        entry["arg_keys"] = sorted(args)
        try:
            result = await tool.handler(self.ctx, args)
            entry["ok"] = True
        except ToolError as e:
            result = f"Error: {e}"
        except Exception as e:
            get_logger().warning(f"agentic_review: tool {name} failed: {type(e).__name__}")
            result = f"Error: {name} failed"
        result = clip_tokens(result, self.ctx.output_max_tokens)
        entry["chars"] = len(result)
        return result
