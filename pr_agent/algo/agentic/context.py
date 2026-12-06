"""Extra codebase context for /review (design/agentic_code_review.md).

``build_agent_context`` returns a text block injected into the review prompt as ``agent_context``. It is
additive and fail-open: when the feature is off or anything goes wrong it returns ``""`` and the review
proceeds diff-only.
"""

import re

from pr_agent.algo.agentic.settings import PRODUCER_CHANGED_FILES, PRODUCER_EXPLORE, load_settings
from pr_agent.algo.file_filter import filter_ignored
from pr_agent.algo.git_patch_processing import quote_diff_filename
from pr_agent.algo.language_handler import filter_bad_extensions
from pr_agent.algo.setting_utils import _as_bool_setting
from pr_agent.algo.token_budget import clip_tokens, get_max_tokens
from pr_agent.algo.token_handler import TokenEncoder
from pr_agent.algo.types import EDIT_TYPE
from pr_agent.config_loader import get_settings
from pr_agent.log import get_logger

DEFAULT_CONTEXT_MAX_TOKENS = 12000
MODEL_WINDOW_SHARE = 0.25
_HEADER = "Full content of changed files at the PR head (line-numbered):"
_SECTION_PREFIX = "File: "
# Every content line starts with a line number, so a section boundary cannot occur inside a file.
_SECTION_SPLIT = re.compile(r"\n\n(?=File: )")
# Each file's patch in the review diff starts with this label line, followed by quote_diff_filename(path).
DIFF_FILE_LABEL = "## File: "


def _context_max_tokens() -> int:
    value = get_settings().get("agentic_review.context_max_tokens", DEFAULT_CONTEXT_MAX_TOKENS)
    try:
        value = int(value)
    except (TypeError, ValueError):
        return DEFAULT_CONTEXT_MAX_TOKENS
    return value if value > 0 else DEFAULT_CONTEXT_MAX_TOKENS


def is_enabled() -> bool:
    return _as_bool_setting(get_settings().get("agentic_review.enabled", False), setting_name="agentic_review.enabled")


def _analyzable_files(diff_files):
    files = filter_bad_extensions(diff_files) if diff_files else []
    try:
        return filter_ignored(files, get_settings().get("config.git_provider", "github")) or []
    except Exception:
        get_logger().warning("agentic_review: ignore filter failed, using unfiltered files", exc_info=True)
        return files


def _count_tokens(text: str) -> int:
    return len(TokenEncoder.get_token_encoder().encode(text, disallowed_special=()))


def _render_section(file) -> str:
    lines = file.head_file.splitlines()
    width = len(str(len(lines)))
    numbered = "\n".join(f"{number:>{width}}| {line}" for number, line in enumerate(lines, 1))
    return f"{_SECTION_PREFIX}{file.filename}\n{numbered}"


def _pack_sections(sections: list[str], max_tokens: int) -> str:
    """Keep whole file sections, in order, within ``max_tokens``; never cut a file part-way."""
    if max_tokens <= 0 or not sections:
        return ""
    used = _count_tokens(_HEADER)
    kept, omitted = [], []
    for section in sections:
        cost = _count_tokens(section) + 2
        if used + cost <= max_tokens:
            kept.append(section)
            used += cost
        else:
            omitted.append(section.split("\n", 1)[0].removeprefix(_SECTION_PREFIX))
    if not kept:
        return ""
    if omitted:
        get_logger().info(f"agentic_review: omitted {len(omitted)} file(s) for size: {omitted}")
    return "\n\n".join([_HEADER, *kept])


def _render_changed_files(files, max_tokens: int) -> str:
    """Render full head content of changed files, smallest first, within ``max_tokens``."""
    candidates = [
        file for file in files
        if file.edit_type not in (EDIT_TYPE.DELETED, EDIT_TYPE.ADDED)  # an added file's patch already shows it whole
        and not getattr(file, "content_fetch_failed", False)
        and getattr(file, "head_file_is_complete", True)
        and isinstance(file.head_file, str)
        and file.head_file.strip()
    ]
    candidates.sort(key=lambda file: len(file.head_file))
    return _pack_sections([_render_section(file) for file in candidates], max_tokens)


async def build_agent_context(reviewer, diff_files) -> str:
    """Return the ``agent_context`` block for one /review run, or ``""``. Never raises."""
    try:
        if not is_enabled():
            return ""
        settings = load_settings()
        producer = settings.producer
        if producer not in (PRODUCER_CHANGED_FILES, PRODUCER_EXPLORE):
            get_logger().warning(f"agentic_review: unsupported producer '{producer}', skipping")
            return ""
        if not diff_files:
            return ""
        files = _analyzable_files(diff_files)
        if not files:
            return ""
        if producer == PRODUCER_EXPLORE:
            from pr_agent.algo.agentic.explore import build_explore_context

            text = await build_explore_context(reviewer, files, settings)
            if text is not None:
                return text
            producer = PRODUCER_CHANGED_FILES  # gated out: fall back to the no-clone producer
        text = _render_changed_files(files, _context_max_tokens())
        get_logger().info("agentic_review: context built", artifact={"producer": producer, "chars": len(text)})
        return text
    except Exception:
        get_logger().warning("agentic_review: context build failed, continuing without it", exc_info=True)
        return ""


def _sections(text: str) -> list[str]:
    return [part for part in _SECTION_SPLIT.split(text) if part.startswith(_SECTION_PREFIX)]


def clip_agent_context(text: str, model: str) -> str:
    """Fit ``text`` to the configured cap and 25% of ``model``'s prompt budget, dropping whole files."""
    if not text:
        return ""
    limit = _context_max_tokens()
    try:
        # Same clamped limit the review prompt budget uses (honours config.max_model_tokens).
        limit = min(limit, int(get_max_tokens(model) * MODEL_WINDOW_SHARE))
    except Exception:
        get_logger().warning(f"agentic_review: no input window for {model}, using configured cap")
    return clip_agent_context_tokens(text, limit)


def clip_agent_context_tokens(text: str, limit: int) -> str:
    """Fit ``text`` to ``limit`` tokens: whole files for the changed-files block, whole lines for explorer notes."""
    if not text or limit <= 0:
        return ""
    try:
        if _count_tokens(text) <= limit:
            return text
        if not text.startswith(_HEADER):  # explorer notes: cut at a line boundary
            return clip_tokens(text, limit, delete_last_line=True)
        return _pack_sections(_sections(text), limit)
    except Exception:
        get_logger().warning("agentic_review: clipping failed, dropping context", exc_info=True)
        return ""


def select_agent_context_for_diff(text: str, diff: str) -> str:
    """Keep the changed-files sections whose patch is in ``diff`` (one prompt or one chunk).

    Explorer notes describe the PR as a whole (callers live in other files), so they are kept whole.
    """
    if not text or not text.startswith(_HEADER):
        return text
    labels = {line.removeprefix(DIFF_FILE_LABEL) for line in (diff or "").splitlines()
              if line.startswith(DIFF_FILE_LABEL)}
    kept = [section for section in _sections(text)
            if quote_diff_filename(section.split("\n", 1)[0].removeprefix(_SECTION_PREFIX)) in labels]
    return "\n\n".join([_HEADER, *kept]) if kept else ""
