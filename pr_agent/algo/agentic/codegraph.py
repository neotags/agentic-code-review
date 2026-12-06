"""Index the PR-head clone with codegraph, and derive the explorer's deterministic seed from the index.

The index is built once per exploration, in the clone's ``.codegraph/`` (any copy from the checkout was removed by
``AgenticRun.ensure_clone``), never as a daemon. Any failure only leaves the codegraph tools out of the run.

Memory: codegraph takes what is available (about 1.3 GB peak RSS on a 1,500-file repository with no limit) but also
finishes in about 600 MB under a 700 MB cgroup limit; under a much tighter limit it thrashes instead of failing.
Address-space limits (``prlimit --as``/``--data``) crash its bundled node at start-up, so the pod's memory limit is
the ceiling and ``index_timeout_sec`` is what stops a thrashing or oversized index.
"""

import asyncio
import os
import re
import shutil
import time

from pr_agent.algo.agentic.sandbox import CommandFailed, child_env, git_env, run_command
from pr_agent.algo.agentic.tools import ToolContext, is_denied
from pr_agent.algo.token_budget import clip_tokens
from pr_agent.algo.types import EDIT_TYPE

INDEX_OUTPUT_MAX_BYTES = 64 * 1024
SEED_MAX_FILES = 10
SEED_MAX_TOKENS = 1000
SEED_TIMEOUT_SEC = 10  # for the whole seed, not per file
SEED_LINE_MAX_CHARS = 600
# First line of `codegraph node --file <path> --symbols-only`, e.g.
#   **pkg/core.py** — 3 symbols, used by 2 files: pkg/app.py, pkg/test_core.py
_NODE_HEADER = re.compile(r"\*\*([^*\n]{1,1024})\*\* — ([^\n]{1,4000})")


class IndexUnavailable(Exception):
    """The index was not built; the message is the reason recorded in the run stats."""


def remove_denied_files(repo_dir: str) -> int:
    """Delete secret-looking files and every symlink from the working tree before indexing; return how many.

    codegraph follows a symlinked file and indexes its target, so a committed link under a harmless name (say
    ``notes.py -> /run/secrets/token``) would put host content in the index. The other tools already refuse
    symlinks, so removing them loses nothing.
    """
    removed = 0
    for directory, dirnames, filenames in os.walk(repo_dir):
        dirnames[:] = [name for name in dirnames if name not in (".git", ".codegraph")]
        links = [name for name in dirnames if os.path.islink(os.path.join(directory, name))]
        dirnames[:] = [name for name in dirnames if name not in links]
        for name in [*filenames, *links]:
            path = os.path.join(directory, name)
            if os.path.islink(path) or is_denied(os.path.relpath(path, repo_dir)):
                try:
                    os.unlink(path)
                    removed += 1
                except OSError:
                    continue
    return removed


async def _tracked_file_count(repo_dir: str, home: str) -> int:
    returncode, output = await run_command(["git", "ls-files", "-z"], cwd=repo_dir, env=git_env(home), timeout=20,
                                           max_bytes=64 * 1024 * 1024)
    if returncode != 0:
        raise IndexUnavailable("ls_files_failed")
    return output.count(b"\x00")


async def build_index(repo_dir: str, home: str, timeout_sec: float, max_files: int) -> None:
    """Build ``<repo_dir>/.codegraph``; raise ``IndexUnavailable`` with a short reason when it is not built."""
    binary = shutil.which("codegraph")
    if binary is None:
        raise IndexUnavailable("missing_binary")
    if timeout_sec < 1:
        raise IndexUnavailable("no_time")
    try:
        if await _tracked_file_count(repo_dir, home) > max_files:
            raise IndexUnavailable("too_many_files")
        await asyncio.to_thread(remove_denied_files, repo_dir)
        returncode, _ = await run_command([binary, "init", "-y", "--local-only", "."], cwd=repo_dir,
                                          env=child_env(home), timeout=timeout_sec,
                                          max_bytes=INDEX_OUTPUT_MAX_BYTES)
    except CommandFailed as e:
        raise IndexUnavailable("timeout") from e
    if returncode != 0 or not os.path.isdir(os.path.join(repo_dir, ".codegraph")):
        raise IndexUnavailable("failed")


async def dependents_seed(ctx: ToolContext, files) -> str:
    """One line per changed file saying which indexed files depend on it, so the explorer starts from fan-in.

    No model call: ``codegraph node --file <path> --symbols-only`` per changed file, header line only.
    """
    binary = shutil.which("codegraph")
    if binary is None:
        return ""
    targets = [file.filename for file in files
               if getattr(file, "edit_type", None) != EDIT_TYPE.DELETED and file.filename
               and not file.filename.startswith("-") and not is_denied(file.filename)][:SEED_MAX_FILES]
    lines = []
    deadline = time.monotonic() + SEED_TIMEOUT_SEC
    for path in targets:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            returncode, output = await run_command(
                [binary, "node", "--path", ".", "--symbols-only", "--file", path], cwd=ctx.repo_dir,
                env=child_env(ctx.home), timeout=remaining, max_bytes=16 * 1024)
        except CommandFailed:
            continue
        text = output.decode("utf-8", errors="replace").strip()
        match = _NODE_HEADER.match(text.splitlines()[0]) if returncode == 0 and text else None
        if match:
            lines.append(f"- {match.group(1)}: {match.group(2)}"[:SEED_LINE_MAX_CHARS])
    return clip_tokens("\n".join(lines), SEED_MAX_TOKENS, delete_last_line=True) if lines else ""
