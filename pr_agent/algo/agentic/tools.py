"""Read-only explorer tools over the PR-head clone.

Every argument comes from a model reading PR-author-controlled text, so it is validated here: fixed argv (no
shell, model text only ever after ``-e``/``--glob``/``--`` or as a path), realpath containment, symlinks and
secret-looking paths rejected, outputs capped. A tool whose binary is missing is not registered, and the codegraph
tools only when the clone's index was built (``codegraph.build_index``).
"""

import fnmatch
import json
import os
import shutil
from dataclasses import dataclass, field

from pr_agent.algo.agentic.cli_tools import make_handler, resolve_binary
from pr_agent.algo.agentic.sandbox import CommandFailed, child_env, git_env, run_command, run_command_with_stderr
from pr_agent.algo.token_budget import clip_tokens
from pr_agent.log import get_logger

MAX_PATTERN_CHARS = 500
MAX_GLOB_CHARS = 200
MAX_GLOBS = 10
MAX_READ_LINES = 400
MAX_LIST_ENTRIES = 300
MAX_QUERY_CHARS = 300
MAX_SYMBOL_CHARS = 200
CODEGRAPH_EXPLORE_MAX_FILES = 4
TOOL_TIMEOUT_SEC = 20
RG_STDERR_MAX_BYTES = 2048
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
    requires_index: bool = False  # offered only when the codegraph index of the clone was built
    external: bool = False  # a host-defined CLI tool: its output may be cited as `[source: <name> <id>]`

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
    # Search hidden paths (.github/) and ignored ones too: the PR author controls .gitignore, so ignore rules could
    # hide tracked code. Secret-looking hits are still dropped by the is_denied filter below.
    argv = [shutil.which("rg"), "--json", "--no-config", "--hidden", "--no-ignore", "--glob", "!.git",
            "--glob", "!.codegraph", "-C", "2", "--max-count", "20",
            "--max-filesize", "1M", "--max-columns", "300", "-e", pattern]
    for glob in globs:
        argv += ["--glob", _validated_text(glob, "glob", MAX_GLOB_CHARS)]
    argv += ["--", "."]
    max_bytes = ctx.output_max_tokens * 16  # also tells the kill at the cap from other kills below
    try:
        returncode, output, errors = await run_command_with_stderr(
            argv, cwd=ctx.repo_dir, env=child_env(ctx.home), timeout=TOOL_TIMEOUT_SEC,
            max_bytes=max_bytes, stderr_max_bytes=RG_STDERR_MAX_BYTES)
    except CommandFailed as e:
        raise ToolError(str(e)) from e
    lines = _search_lines(output)
    # 0 = matches, 1 = none. A signal with stdout full is the kill at the output cap: the matches are only cut short.
    capped = returncode < 0 and len(output) >= max_bytes
    if returncode > 1 or (returncode < 0 and not capped):
        rejection = _rg_rejection(errors)
        if rejection and not lines:
            raise ToolError(f"rg rejected the arguments (Rust regex: no look-around, no backreferences, no \\n; "
                            f"globs are gitignore-style):\n{rejection}")
        # Matches plus an error (an unreadable file), or an error that is not about the arguments.
        message = errors.decode("utf-8", "replace").strip()
        get_logger().warning("agentic_review: rg exited with an error",
                             artifact={"returncode": returncode, "stderr": message.splitlines()[0][:200] if message
                                       else ""})
        if not lines:
            raise ToolError("search failed")
    if not lines:
        return "No matches."
    return "\n".join(lines)


def _rg_rejection(stderr: bytes) -> str:
    """rg's complaint about the pattern or a glob, without its hints about flags the model cannot pass; '' if none.

    A file-level error (``rg: ./path: ... (os error N)``) is not about the arguments, so it gives ''. Only the start
    of rg's own line is checked: a rejected pattern, echoed on an indented line, may contain "(os error", and a long
    path can push the suffix past the stderr cap.
    """
    kept = []
    # Split on "\n" only, as rg does: splitlines() would also break an echoed pattern at "\r" or "\u2028".
    for line in stderr.decode("utf-8", "replace").split("\n"):
        if line.startswith("Consider enabling"):  # --pcre2 / --multiline hints, and what follows them
            break
        if line.startswith(("rg: ./", "rg: .:")):  # rg names the path first; its argument errors never start so
            return ""
        kept.append(line)
    return "\n".join(kept).strip()


def _search_lines(output: bytes) -> list[str]:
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
    return lines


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


def _codegraph_argument(value, name: str, max_chars: int) -> str:
    value = _validated_text(value, name, max_chars).strip()
    if not value or value.startswith("-"):
        raise ToolError(f"{name} must not be empty or start with '-'")
    return value


async def _run_codegraph(ctx: ToolContext, subcommand: str, options: list[str], argument: str) -> str:
    # The model's text only ever follows "--" (or a fixed option), so it cannot become a codegraph flag.
    argv = [shutil.which("codegraph"), subcommand, "--path", ".", *options, "--", argument]
    try:
        returncode, output = await run_command(
            argv, cwd=ctx.repo_dir, env=child_env(ctx.home), timeout=TOOL_TIMEOUT_SEC,
            max_bytes=ctx.output_max_tokens * 16)
    except CommandFailed as e:
        raise ToolError(str(e)) from e
    if returncode != 0:
        raise ToolError(f"codegraph {subcommand} failed")
    text = output.decode("utf-8", errors="replace")
    for root in {os.path.realpath(ctx.repo_dir), ctx.repo_dir}:  # keep paths repository-relative
        text = text.replace(root + os.sep, "")
    return text.strip() or "No results."


def _file_option(args: dict) -> list[str]:
    if not args.get("file"):
        return []
    return ["--file", _codegraph_argument(args.get("file"), "file", 1024)]


async def codegraph_explore(ctx: ToolContext, args: dict) -> str:
    query = _codegraph_argument(args.get("query"), "query", MAX_QUERY_CHARS)
    return await _run_codegraph(ctx, "explore", ["--max-files", str(CODEGRAPH_EXPLORE_MAX_FILES)], query)


async def codegraph_callers(ctx: ToolContext, args: dict) -> str:
    symbol = _codegraph_argument(args.get("symbol"), "symbol", MAX_SYMBOL_CHARS)
    return await _run_codegraph(ctx, "callers", [*_file_option(args), "--limit", "30"], symbol)


async def codegraph_impact(ctx: ToolContext, args: dict) -> str:
    symbol = _codegraph_argument(args.get("symbol"), "symbol", MAX_SYMBOL_CHARS)
    return await _run_codegraph(ctx, "impact", [*_file_option(args), "--depth", "2"], symbol)


_SYMBOL_PARAMETERS = {"type": "object", "properties": {
    "symbol": {"type": "string", "description": "Function, method, class or constant name, for example "
                                                "parse_config or Loader.load"},
    "file": {"type": "string", "description": "Optional path or path suffix of the defining file, to pick one of "
                                              "several definitions"},
}, "required": ["symbol"]}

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
    Tool("codegraph_explore",
         "Ask the code index about an area: give symbol names, file names or a short question. Returns the "
         "line-numbered source of the relevant symbols, their callers and callees, and the tests that use them, in "
         "one call. Prefer it to several searches and reads.",
         {"type": "object", "properties": {
             "query": {"type": "string", "description": "for example \"parse_config Loader.load\""},
         }, "required": ["query"]},
         codegraph_explore, required_binary="codegraph", requires_index=True),
    Tool("codegraph_callers",
         "List every function and file that calls or imports a symbol, with path:line, from the code index.",
         _SYMBOL_PARAMETERS, codegraph_callers, required_binary="codegraph", requires_index=True),
    Tool("codegraph_impact",
         "List the symbols and files affected by changing a symbol (its dependents, two levels deep), from the "
         "code index.",
         _SYMBOL_PARAMETERS, codegraph_impact, required_binary="codegraph", requires_index=True),
)
CODEGRAPH_TOOLS = tuple(tool.name for tool in ALL_TOOLS if tool.requires_index)


@dataclass
class ToolRegistry:
    ctx: ToolContext
    tools: dict = field(default_factory=dict)
    log: list = field(default_factory=list)  # audit: tool name, argument keys, result size
    sources: dict = field(default_factory=dict)  # external tool name -> texts (arguments, output) it has returned

    @classmethod
    def build(cls, ctx: ToolContext, enabled, index_ready: bool = False, cli_tools=(),
              extra_path: tuple[str, ...] = ()) -> ToolRegistry:
        registry = cls(ctx)
        for tool in ALL_TOOLS:
            if tool.name not in enabled or (tool.requires_index and not index_ready):
                continue
            if tool.required_binary and shutil.which(tool.required_binary) is None:
                get_logger().info(f"agentic_review: {tool.required_binary} not found, {tool.name} disabled")
                continue
            registry.tools[tool.name] = tool
        for spec in cli_tools:
            binary = resolve_binary(spec, extra_path)
            if binary is None:
                get_logger().info(f"agentic_review: {spec.argv[0]} not found, {spec.name} disabled")
                continue
            parameters = {"type": "object", "required": list(spec.params), "properties": {
                name: {"type": "string", "description": param.description} for name, param in spec.params.items()}}
            registry.tools[spec.name] = Tool(spec.name, spec.description, parameters,
                                             make_handler(spec, binary, extra_path), external=True)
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
            if tool.external:
                result = clip_tokens(result, self.ctx.output_max_tokens)
                self.sources.setdefault(name, []).extend([*(str(v) for v in args.values()), result])
        except ToolError as e:
            result = f"Error: {e}"
        except Exception as e:
            get_logger().warning(f"agentic_review: tool {name} failed: {type(e).__name__}")
            result = f"Error: {name} failed"
        result = clip_tokens(result, self.ctx.output_max_tokens)
        entry["chars"] = len(result)
        return result
