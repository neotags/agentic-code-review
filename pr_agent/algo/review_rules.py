"""Team review rules from REVIEW.md files, loaded on demand for the directories a PR touches.

A ``REVIEW.md`` (name configurable through ``config.review_rules_files``) may sit at the repository root and in any
subdirectory. Only the ones on the path from the root to a changed file are fetched, and always from the default
branch: a PR cannot add or edit the rules that review it. A rule file applies to changed files under its directory.
"""

import asyncio
import functools
import posixpath
from dataclasses import dataclass
from html import escape

from pr_agent.algo.git_patch_processing import quote_diff_filename
from pr_agent.algo.repo_context import _get_markdown_fence, _split_instruction_lines
from pr_agent.algo.setting_utils import _as_bool_setting
from pr_agent.config_loader import get_settings
from pr_agent.git_providers.git_provider import GitProvider
from pr_agent.log import get_logger

DEFAULT_FILES = ("REVIEW.md",)
DEFAULT_MAX_LINES = 300
DEFAULT_MAX_FILES = 30
# Each candidate is one provider API call, and a repository's .pr_agent.toml may set the cap.
HARD_MAX_FILES = 50
# A rule file larger than this is cut before rendering; REVIEW.md is guidance, not a document store.
MAX_FILE_CHARS = 64 * 1024
# Lines alone do not bound the prompt: a few very long lines would pass the line cap.
MAX_TOTAL_CHARS = 40_000
DIFF_FILE_LABEL = "## File: "
INTRO = (
    "Team review rules written by the repository maintainers (REVIEW.md, read from the default branch). Apply each "
    "file only to the changed files under its scope directory; on a conflict the file with the deeper scope wins."
)


@dataclass(frozen=True)
class ReviewRule:
    path: str
    scope: str
    content: str


def _as_count(raw, default: int, upper: int | None = None) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    value = max(0, value)
    return min(value, upper) if upper is not None else value


def rule_file_names() -> tuple[str, ...]:
    value = get_settings().config.get("review_rules_files", list(DEFAULT_FILES))
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        get_logger().warning("review_rules_files should be a list of file names; skipping review rules")
        return ()
    # Plain base names only: a name with a directory part would escape the per-directory lookup.
    return tuple(dict.fromkeys(
        name.strip() for name in value if isinstance(name, str) and name.strip() and "/" not in name
    ))


def _normalize(path: str) -> str | None:
    path = posixpath.normpath((path or "").strip().lstrip("/"))
    if path in ("", ".") or path.startswith("../") or path == "..":
        return None
    # A control character (a newline in a file name, say) never occurs in a path a team names a rule file after.
    if any(ord(char) < 32 or ord(char) == 127 for char in path):
        return None
    return path


def changed_paths(diff_files) -> list[str]:
    """Current path of every changed file (a rename counts under its new path), deduplicated, in diff order."""
    paths = []
    for file in diff_files or ():
        name = getattr(file, "filename", None)
        normalized = _normalize(name) if isinstance(name, str) else None
        if normalized:
            paths.append(normalized)
    return list(dict.fromkeys(paths))


def candidate_paths(paths: list[str], names: tuple[str, ...], max_files: int) -> list[str]:
    """Rule-file paths to probe: every ancestor directory (root included) of every changed path, shallowest first."""
    directories = {""}
    for path in paths:
        parent = posixpath.dirname(path)
        while parent:
            directories.add(parent)
            parent = posixpath.dirname(parent)
    ordered = sorted(directories, key=lambda d: (d.count("/") + 1 if d else 0, d))
    candidates = [posixpath.join(directory, name) for directory in ordered for name in names]
    if len(candidates) > max_files:
        get_logger().warning(
            f"review_rules: probing {max_files} of {len(candidates)} candidate files; deeper directories are skipped")
    return candidates[:max_files]


def _provider_supports_file_fetching(git_provider) -> bool:
    method = getattr(type(git_provider), "get_repo_file_content", None)
    return method is not None and method is not GitProvider.get_repo_file_content


def is_enabled() -> bool:
    return bool(rule_file_names()) and _as_bool_setting(
        get_settings().config.get("review_rules_enabled", True), setting_name="config.review_rules_enabled"
    )


def _path_cache(git_provider) -> dict:
    cache = getattr(git_provider, "_review_rules_cache", None)
    if cache is None:
        cache = {}
        try:
            git_provider._review_rules_cache = cache
        except Exception:  # a provider that refuses attributes just goes uncached
            pass
    return cache


_FAILED = object()


async def _fetch(git_provider, path: str) -> ReviewRule | None | object:
    try:
        content = await asyncio.to_thread(
            functools.partial(git_provider.get_repo_file_content, path, from_default_branch=True))
    except Exception as e:
        # Providers return "" for a missing file, so a raise is a real failure (auth, rate limit, 5xx).
        get_logger().warning(f"review_rules: could not read {path}, its rules are not applied: {type(e).__name__}")
        return _FAILED
    if isinstance(content, bytes):
        content = content.decode("utf-8", errors="replace")
    if not isinstance(content, str) or not content.strip():
        return None
    return ReviewRule(path, posixpath.dirname(path), content[:MAX_FILE_CHARS])


async def load_review_rules(git_provider, diff_files) -> list[ReviewRule]:
    """Fetch the rule files that apply to the changed files. Fail-open: any problem yields fewer or no rules."""
    try:
        names = rule_file_names()
        if not names or not is_enabled() or not _provider_supports_file_fetching(git_provider):
            return []
        paths = changed_paths(diff_files)
        if not paths:
            return []
        max_files = _as_count(
            get_settings().config.get("review_rules_max_files", DEFAULT_MAX_FILES), DEFAULT_MAX_FILES, HARD_MAX_FILES)
        candidates = candidate_paths(paths, names, max_files)
        # One provider instance serves the whole request and not every provider client is thread-safe, so the
        # reads run one at a time (off the event loop). Results are cached per path: per-commit review loads
        # rules once per commit; a missing file is cached as None, a failed read is not cached.
        cache = _path_cache(git_provider)
        rules = []
        for path in candidates:
            if path not in cache:
                result = await _fetch(git_provider, path)
                if result is _FAILED:  # not cached: a later commit may succeed
                    continue
                cache[path] = result
            if cache[path] is not None:
                rules.append(cache[path])
        get_logger().info("review_rules: loaded", artifact={"candidates": len(candidates), "found": len(rules)})
        return rules
    except Exception:
        get_logger().warning("review_rules: loading failed, continuing without rules", exc_info=True)
        return []


def _applies(rule: ReviewRule, paths: list[str]) -> bool:
    return not rule.scope or any(path.startswith(rule.scope + "/") for path in paths)


def paths_in_diff(paths: list[str], diff: str) -> list[str]:
    """The changed paths whose patch is in ``diff`` (one prompt or one chunk); all of them when it has no labels."""
    labels = {line.removeprefix(DIFF_FILE_LABEL) for line in (diff or "").splitlines()
              if line.startswith(DIFF_FILE_LABEL)}
    if not labels:
        return paths
    return [path for path in paths if quote_diff_filename(path) in labels]


def render_review_rules(rules: list[ReviewRule], paths: list[str], max_lines: int | None = None) -> str:
    """Render the rules whose scope covers ``paths``, shallowest first, within a line budget."""
    if max_lines is None:
        max_lines = _as_count(get_settings().config.get("review_rules_max_lines", DEFAULT_MAX_LINES), DEFAULT_MAX_LINES)
    selected = sorted((rule for rule in rules if _applies(rule, paths)), key=lambda r: r.path.count("/"))
    if not selected or max_lines <= 0:
        return ""
    parts = [INTRO, "<review_rules>"]
    omitted = []
    chars_left = MAX_TOTAL_CHARS
    for index, rule in enumerate(selected):
        # Reserve the file header and footer lines, the closing tag and a possible omission note.
        available = max_lines - len(parts) - 7
        if available < 1:
            omitted = selected[index:]
            break
        if chars_left <= 0:
            omitted = selected[index:]
            break
        content = rule.content[:chars_left]
        lines, truncated = _split_instruction_lines(content, available)
        truncated = truncated or len(content) < len(rule.content)
        chars_left -= len(content)
        if truncated:
            lines[-1:] = ["...(truncated)..."] if lines else []
        fence = _get_markdown_fence("\n".join(lines))
        scope = rule.scope or "repo-root"
        parts += [f'<file path="{escape(rule.path, quote=True)}" scope="{escape(scope, quote=True)}">',
                  f"{fence}markdown", *lines, fence, "</file>"]
        if truncated:
            omitted = selected[index + 1:]
            break
    if omitted:
        names = ", ".join(rule.path for rule in omitted)
        parts.append(f"(not shown, over the line budget: {names})")
        get_logger().info(f"review_rules: omitted {len(omitted)} file(s) for size: {names}")
    parts.append("</review_rules>")
    base_names = set(rule_file_names())
    edited = sum(1 for path in paths if posixpath.basename(path) in base_names)
    if edited:
        # A fixed sentence: the changed paths are PR-author text and must not reach the prompt outside a data block.
        parts.append(f"Note: this PR changes {edited} rule file(s); the rules above are the default-branch versions.")
    return "\n".join(parts)
