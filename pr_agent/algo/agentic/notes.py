"""Deterministic post-processing of explorer notes before they reach the review prompt."""

import os
import re

# Bounded quantifiers keep this linear on long, PR-author-influenced notes.
_CITATION = re.compile(r"(?<![\w./-])([\w.][\w./-]{0,299}\.[A-Za-z0-9]{1,10}):(\d{1,7})(?:-(\d{1,7}))?")


def _line_count(repo_dir: str, relpath: str, cache: dict) -> int | None:
    if relpath in cache:
        return cache[relpath]
    count = None
    root = os.path.realpath(repo_dir)
    candidate = os.path.realpath(os.path.join(root, relpath))
    if candidate.startswith(root + os.sep) and os.path.isfile(candidate) and not os.path.islink(
            os.path.join(root, relpath)):
        with open(candidate, "rb") as handle:
            count = handle.read(8 * 1024 * 1024).count(b"\n") + 1
    cache[relpath] = count
    return count


def verify_citations(notes: str, repo_dir: str) -> tuple[str, int]:
    """Drop note lines citing a ``path:line`` that does not exist in the clone; return ``(notes, dropped)``.

    This proves a location exists, not that the claim is true; the review prompt still says to verify.
    """
    cache: dict = {}
    kept, dropped = [], 0
    for line in notes.splitlines():
        citations = _CITATION.findall(line)
        valid = True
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
