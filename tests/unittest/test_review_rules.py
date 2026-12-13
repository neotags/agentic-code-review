from types import SimpleNamespace

import pytest

from pr_agent.algo import review_rules
from pr_agent.algo.review_rules import (
    ReviewRule,
    candidate_paths,
    changed_paths,
    load_review_rules,
    paths_in_diff,
    render_review_rules,
)
from pr_agent.git_providers.git_provider import GitProvider


def _files(*names, old=None):
    return [SimpleNamespace(filename=n, old_filename=old) for n in names]


class FakeProvider:
    def __init__(self, files):
        self.files = files
        self.calls = []

    def get_repo_file_content(self, file_path, from_default_branch=False):
        self.calls.append((file_path, from_default_branch))
        if file_path not in self.files:
            raise FileNotFoundError(file_path)
        return self.files[file_path]


def test_candidates_are_ancestors_only_shallowest_first():
    out = candidate_paths(["svc/a/b/x.py", "svc/other/y.py", "top.py"], ("REVIEW.md",), 30)
    assert out == ["REVIEW.md", "svc/REVIEW.md", "svc/a/REVIEW.md", "svc/other/REVIEW.md", "svc/a/b/REVIEW.md"]


def test_candidates_capped_keeps_shallow():
    out = candidate_paths(["a/b/c/d/x.py"], ("REVIEW.md",), 2)
    assert out == ["REVIEW.md", "a/REVIEW.md"]


def test_changed_paths_include_rename_source_and_reject_traversal():
    files = _files("new/x.py", "../evil.py", old="old/x.py")
    assert changed_paths(files) == ["new/x.py", "old/x.py"]


async def test_load_reads_default_branch_and_skips_missing():
    provider = FakeProvider({"REVIEW.md": "root rule", "svc/REVIEW.md": "svc rule", "unrelated/REVIEW.md": "no"})
    rules = await load_review_rules(provider, _files("svc/a/x.py"))
    assert [r.path for r in rules] == ["REVIEW.md", "svc/REVIEW.md"]
    assert all(from_default for _, from_default in provider.calls)
    assert "unrelated/REVIEW.md" not in [p for p, _ in provider.calls]


async def test_load_disabled_and_unsupported_provider(monkeypatch):
    provider = FakeProvider({"REVIEW.md": "x"})
    monkeypatch.setattr(review_rules, "rule_file_names", lambda: ())
    assert await load_review_rules(provider, _files("a.py")) == []
    monkeypatch.undo()

    class Bare:
        get_repo_file_content = GitProvider.get_repo_file_content

    assert await load_review_rules(Bare(), _files("a.py")) == []


def test_render_scopes_by_changed_paths_and_orders_by_depth():
    rules = [ReviewRule("svc/REVIEW.md", "svc", "svc rule"), ReviewRule("REVIEW.md", "", "root rule"),
             ReviewRule("lib/REVIEW.md", "lib", "lib rule")]
    text = render_review_rules(rules, ["svc/x.py"], 100)
    assert text.index("root rule") < text.index("svc rule")
    assert "lib rule" not in text
    assert 'scope="svc"' in text and 'scope="repo-root"' in text
    assert render_review_rules(rules, ["other/x.py"], 100).count("<file ") == 1


def test_render_respects_line_budget_and_names_omitted():
    rules = [ReviewRule("REVIEW.md", "", "\n".join(f"line {i}" for i in range(50))),
             ReviewRule("svc/REVIEW.md", "svc", "svc rule")]
    text = render_review_rules(rules, ["svc/x.py"], 20)
    assert len(text.splitlines()) <= 22
    assert "svc/REVIEW.md" in text and "(not shown" in text


def test_render_notes_pr_edited_rule_file():
    text = render_review_rules([ReviewRule("REVIEW.md", "", "r")], ["REVIEW.md", "a.py"], 50)
    assert "this PR changes REVIEW.md" in text


def test_render_empty_when_no_rule_applies():
    assert render_review_rules([], ["a.py"], 50) == ""


def test_paths_in_diff_filters_to_chunk_and_keeps_all_without_labels():
    paths = ["a/x.py", "b/y.py"]
    assert paths_in_diff(paths, "## File: 'a/x.py'\n@@ ...") == ["a/x.py"]
    assert paths_in_diff(paths, "no labels") == paths


@pytest.mark.parametrize("value", ["REVIEW.md", ["REVIEW.md", "dir/REVIEW.md", 3]])
def test_rule_file_names_accepts_string_and_drops_paths(monkeypatch, value):
    from pr_agent.config_loader import get_settings
    get_settings().set("config.review_rules_files", value)
    try:
        assert review_rules.rule_file_names() == ("REVIEW.md",)
    finally:
        get_settings().set("config.review_rules_files", ["REVIEW.md"])
