"""Per-review clone of the PR head for the agentic explorer.

``AgenticRun`` is owned by the ``PRReviewer`` outside the state ``_run_review`` resets, created lazily by the
first producer call and closed in ``PRReviewer.run``'s ``finally``. Per-commit runs and ``_review_as_one``
re-entering ``_run_review`` therefore reuse it; chunks and fallback attempts never call the producer.
"""

import asyncio
import os
import shutil
import tempfile

from pr_agent.algo.agentic.sandbox import git_env
from pr_agent.log import get_logger

# PR-author-controlled tool state that must never be trusted from a checkout.
_UNTRUSTED_TOOL_DIRS = (".codegraph",)


def _tree_size_bytes(root: str, limit: int) -> int:
    total = 0
    for directory, dirnames, filenames in os.walk(root):
        if ".git" in dirnames and directory == root:
            dirnames.remove(".git")
        for name in filenames:
            try:
                total += os.lstat(os.path.join(directory, name)).st_size
            except OSError:
                continue
            if total > limit:
                return total
    return total


class AgenticRun:
    def __init__(self):
        self.lock = asyncio.Lock()
        self._tmp = None
        self.repo_dir: str | None = None
        self.home: str | None = None
        self.head_sha: str | None = None
        self.clone_error: str | None = None
        self.explorations = 0
        self.notes: str | None = None  # cached producer output, reused across per-commit runs

    async def ensure_clone(self, git_provider, timeout_sec: int, max_size_mb: int) -> bool:
        """Clone the PR head once; later calls reuse the checkout (or the recorded failure)."""
        if self.repo_dir or self.clone_error:
            return self.repo_dir is not None
        self._tmp = tempfile.mkdtemp(prefix="pr-agent-agentic-")
        self.home = os.path.join(self._tmp, "home")
        os.mkdir(self.home)
        repo_dir = os.path.join(self._tmp, "repo")
        try:
            self.head_sha = await asyncio.to_thread(
                git_provider.clone_pr_head, repo_dir, git_env(self.home), timeout_sec)
            for name in _UNTRUSTED_TOOL_DIRS:
                shutil.rmtree(os.path.join(repo_dir, name), ignore_errors=True)
            limit = max_size_mb * 1024 * 1024
            if await asyncio.to_thread(_tree_size_bytes, repo_dir, limit) > limit:
                raise RuntimeError(f"checkout exceeds clone_max_size_mb={max_size_mb}")
            self.repo_dir = repo_dir
            return True
        except Exception as e:
            # The provider never puts the token in argv, but redact anyway before logging.
            from pr_agent.git_providers.git_provider import redact_credentials

            self.clone_error = type(e).__name__
            get_logger().warning(f"agentic_review: clone failed: {redact_credentials(e)}")
            shutil.rmtree(repo_dir, ignore_errors=True)
            return False

    def close(self) -> None:
        if self._tmp:
            shutil.rmtree(self._tmp, ignore_errors=True)
        self._tmp = self.repo_dir = None


def get_agentic_run(reviewer) -> AgenticRun:
    run = getattr(reviewer, "_agentic_run", None)
    if run is None:
        run = AgenticRun()
        reviewer._agentic_run = run
    return run


def close_agentic_run(reviewer) -> None:
    run = getattr(reviewer, "_agentic_run", None)
    if run is not None:
        run.close()
        reviewer._agentic_run = None
