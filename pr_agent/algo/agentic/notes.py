"""Deterministic post-processing of explorer notes before they reach the review prompt."""

import os
import re

# Bounded quantifiers keep this linear on long, PR-author-influenced notes. The path needs no extension, so
# `Makefile:40` is checked too; bare words such as the `10` of `10:30` are told apart in ``_is_citation``.
_CITATION = re.compile(r"(?<![\w./-])([\w.][\w./-]{0,299}):(\d{1,7})(?:-(\d{1,7}))?")
# `[source: jira_issue AIC-123]`: a fact taken from a host-defined CLI tool, checked against what that tool returned.
_SOURCE = re.compile(r"\[source:\s{0,4}([a-z][a-z0-9_]{0,39})\s{1,4}([^\]\n]{1,200})\]")
_BULLET = re.compile(r"\s{0,8}(?:[-*+]|\d{1,3}[.)])\s")
_READ_LIMIT = 8 * 1024 * 1024


def _resolve(repo_dir: str, relpath: str) -> str | None:
    """Return the real path of a regular, non-symlinked file inside the clone, or None."""
    root = os.path.realpath(repo_dir)
    candidate = os.path.realpath(os.path.join(root, relpath))
    if candidate.startswith(root + os.sep) and os.path.isfile(candidate) and not os.path.islink(
            os.path.join(root, relpath)):
        return candidate
    return None


def _line_count(repo_dir: str, relpath: str, cache: dict) -> int | None:
    if relpath in cache:
        return cache[relpath]
    count = None
    candidate = _resolve(repo_dir, relpath)
    if candidate:
        with open(candidate, "rb") as handle:
            data = handle.read(_READ_LIMIT)
        # A final line without a newline still counts; a trailing newline does not start another line.
        count = data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)
    cache[relpath] = count
    return count


def _is_citation(path: str, repo_dir: str) -> bool:
    """A path with a directory or an extension is a citation; a bare word only when that file exists."""
    if "/" in path or "." in path.lstrip("."):
        return True
    return _resolve(repo_dir, path) is not None


def _seen(ident: str, outputs) -> bool:
    """Whether ``ident`` appears as a whole token in one of the tool outputs (``AIC-7`` is not found in ``AIC-70``)."""
    if not ident:
        return False
    pattern = re.compile(rf"(?<![\w-]){re.escape(ident)}(?![\w-])")
    return any(pattern.search(text) for text in outputs)


def verify_citations(notes: str, repo_dir: str, sources: dict | None = None) -> tuple[str, int]:
    """Drop note lines citing a ``path:line`` that does not exist in the clone, and bullets that cite nothing.

    Returns ``(notes, dropped)``. Headings, blank lines and other non-bullet lines are kept as they are. This
    proves a location exists, not that the claim is true; the review prompt still says to verify.

    ``sources`` maps an external tool name to the outputs it returned in this run: a ``[source: tool id]`` citation
    holds only when ``id`` appears in one of them as a whole token. Arguments do not count: the model wrote them.
    """
    sources = sources or {}
    cache: dict = {}
    kept, dropped = [], 0
    for line in notes.splitlines():
        cited = _SOURCE.findall(line)
        # `[source: tool AIC-1, AIC-2]` cites two ids; each must have been seen.
        sources_ok = all(_seen(one, sources.get(tool, ())) for tool, ident in cited
                         for one in (part.strip() for part in ident.split(",")) if one)
        citations = [match for match in _CITATION.findall(_SOURCE.sub("", line)) if _is_citation(match[0], repo_dir)]
        valid = sources_ok and (bool(citations) or bool(cited) or not _BULLET.match(line))
        for path, start, end in citations:
            count = _line_count(repo_dir, path, cache)
            last = int(end or start)
            if count is None or int(start) < 1 or last > count or last < int(start):
                valid = False
                break
        if valid:
            kept.append(line)
        else:
            dropped += 1
    return "\n".join(kept).strip(), dropped
