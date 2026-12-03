"""Phase 0 of the agentic review: the ``agent_context`` producer, clipping, prompt block and config gates."""

import copy
from types import SimpleNamespace

import pytest
from jinja2 import Environment, StrictUndefined
from starlette_context import context, request_cycle_context

from pr_agent.algo.agentic import build_agent_context, clip_agent_context
from pr_agent.algo.agentic import context as agentic_context
from pr_agent.algo.types import EDIT_TYPE, FilePatchInfo
from pr_agent.config_loader import get_settings, global_settings
from pr_agent.config_security import is_repo_host_only_key
from pr_agent.git_providers import utils as git_utils


def _file(name, head, edit_type=EDIT_TYPE.MODIFIED, **kwargs):
    return FilePatchInfo("", head, "@@ -1 +1 @@\n-a\n+b", name, edit_type=edit_type, **kwargs)


@pytest.fixture
def agentic_on(monkeypatch):
    settings = get_settings()
    monkeypatch.setitem(settings.agentic_review, "enabled", True)
    monkeypatch.setitem(settings.agentic_review, "context_max_tokens", 12000)
    return settings


REVIEWER = SimpleNamespace(git_provider=SimpleNamespace())


async def test_disabled_returns_empty():
    assert get_settings().agentic_review.enabled is False
    assert await build_agent_context(REVIEWER, [_file("a.py", "x = 1\n")]) == ""


async def test_renders_line_numbered_head_content(agentic_on):
    text = await build_agent_context(REVIEWER, [_file("a.py", "x = 1\ny = 2\n")])
    assert "File: a.py" in text
    assert "1| x = 1" in text and "2| y = 2" in text


@pytest.mark.parametrize("diff_files", [None, []])
async def test_no_files_returns_empty(agentic_on, diff_files):
    assert await build_agent_context(REVIEWER, diff_files) == ""


async def test_skips_deleted_added_unreadable_and_filtered_files(agentic_on):
    files = [
        _file("deleted.py", "old", EDIT_TYPE.DELETED),
        _file("added.py", "new", EDIT_TYPE.ADDED),
        _file("failed.py", "x", content_fetch_failed=True),
        _file("partial.py", "x", head_file_is_complete=False),
        _file("image.png", "binary"),
        _file("empty.py", "  \n"),
    ]
    assert await build_agent_context(REVIEWER, files) == ""


async def test_smallest_files_first_within_budget(agentic_on, monkeypatch):
    monkeypatch.setitem(get_settings().agentic_review, "context_max_tokens", 80)
    files = [_file("big.py", "x = 1\n" * 500), _file("small.py", "y = 2\n")]
    text = await build_agent_context(REVIEWER, files)
    assert "small.py" in text
    assert "big.py" not in text


def test_clip_drops_whole_files_never_cuts_one(monkeypatch):
    sections = [agentic_context._render_section(_file(f"f{i}.py", "value = 1\n" * (20 * i))) for i in (1, 2, 8)]
    text = agentic_context._pack_sections(sections, 100_000)
    monkeypatch.setattr(agentic_context, "get_max_tokens", lambda model, **kw: 4 * 400)
    clipped = clip_agent_context(text, "small-model")
    assert "File: f1.py" in clipped and "File: f8.py" not in clipped
    kept = [part for part in agentic_context._SECTION_SPLIT.split(clipped) if part.startswith("File: ")]
    assert kept == [section for section in sections if section in kept]  # every kept file is whole
    assert "truncated" not in clipped


def test_clip_honours_clamped_model_budget(monkeypatch):
    calls = []

    def max_tokens(model, **kwargs):
        calls.append(kwargs)
        return 1000

    monkeypatch.setattr(agentic_context, "get_max_tokens", max_tokens)
    text = agentic_context._pack_sections([agentic_context._render_section(_file("a.py", "z = 1\n" * 400))], 10**6)
    assert clip_agent_context(text, "m") == ""
    assert calls == [{}]  # never ignore_max_model_tokens=True


async def test_never_raises(agentic_on, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(agentic_context, "_render_changed_files", boom)
    assert await build_agent_context(REVIEWER, [_file("a.py", "x")]) == ""


async def test_unknown_producer_returns_empty(agentic_on, monkeypatch):
    monkeypatch.setitem(get_settings().agentic_review, "producer", "explore")
    assert await build_agent_context(REVIEWER, [_file("a.py", "x = 1\n")]) == ""


@pytest.mark.parametrize("value", ["12000", "garbage", -5, 0])
def test_context_max_tokens_parses_defensively(monkeypatch, value):
    monkeypatch.setitem(get_settings().agentic_review, "context_max_tokens", value)
    assert agentic_context._context_max_tokens() > 0


def test_clip_falls_back_to_configured_cap_when_window_unknown(monkeypatch):
    def unknown(model, **kw):
        raise Exception("no limit")

    monkeypatch.setattr(agentic_context, "get_max_tokens", unknown)
    assert clip_agent_context("short text", "mystery-model") == "short text"


@pytest.mark.parametrize("agent_context", ["", "CONTEXT-MARKER"])
def test_prompt_renders_with_and_without_agent_context(agent_context):
    from tests.unittest.test_pr_reviewer_prompt_contract import _referenced_variables

    names = _referenced_variables("system") | _referenced_variables("user")
    assert "agent_context" in names
    variables = dict.fromkeys(names, "")
    variables.update(agent_context=agent_context)
    env = Environment(undefined=StrictUndefined)
    user = env.from_string(get_settings().pr_review_prompt.user).render(variables)
    system = env.from_string(get_settings().pr_review_prompt.system).render(variables)
    variables.update(agent_context_begin="<<<BEGIN>>>", agent_context_end="<<<END>>>")
    user = env.from_string(get_settings().pr_review_prompt.user).render(variables)
    # PR-head content is untrusted: only in the user prompt, inside unpredictable boundary markers.
    assert "CONTEXT-MARKER" not in system
    assert ("<<<BEGIN>>>\nCONTEXT-MARKER\n<<<END>>>" in user) == bool(agent_context)
    assert ("codebase context" in system.lower()) == bool(agent_context)


def test_reviewer_vars_always_define_agent_context(monkeypatch):
    from tests.unittest.test_pr_reviewer_prompt_contract import _build_reviewer

    reviewer_vars = _build_reviewer(monkeypatch).vars
    assert reviewer_vars["agent_context"] == ""
    assert reviewer_vars["agent_context_begin"].startswith("<<<AGENT_CONTEXT_")
    assert reviewer_vars["agent_context_end"].endswith("_END>>>")


class _StopAfterFit(Exception):
    pass


@pytest.mark.parametrize("previous_findings", ["", "earlier"])
async def test_over_budget_context_is_dropped_not_fatal(monkeypatch, previous_findings):
    """An agent_context that overflows the prompt budget is shed so the review still runs diff-only."""
    from pr_agent.algo.token_budget import FallbackEligibleError
    from pr_agent.commands import pr_reviewer as reviewer_module

    seen = []

    def fit(pr, prompt_vars, *args, **kwargs):
        seen.append((prompt_vars["agent_context"], prompt_vars["previous_findings"]))
        if prompt_vars["agent_context"]:
            raise FallbackEligibleError("too big")
        return dict(prompt_vars), object()

    async def stop(*args, **kwargs):
        raise _StopAfterFit

    monkeypatch.setattr(reviewer_module, "fit_related_tickets_to_prompt_budget", fit)
    monkeypatch.setattr(reviewer_module, "run_diff_preparation", stop)
    monkeypatch.setattr(agentic_context, "get_max_tokens", lambda model, **kw: 10**6)
    reviewer = reviewer_module.PRReviewer.__new__(reviewer_module.PRReviewer)
    reviewer.git_provider = SimpleNamespace(pr=None)
    reviewer.ai_handler = None
    reviewer._raw_prompt_vars = {"agent_context": "File: a.py\n1| x", "previous_findings": previous_findings}
    with pytest.raises(_StopAfterFit):
        await reviewer._prepare_prediction("model")
    assert seen[0][0] and seen[1] == ("", previous_findings)
    assert reviewer.vars["agent_context"] == ""
    assert reviewer._raw_prompt_vars["agent_context"]  # the raw copy is kept for the next model attempt


# --- config security ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["allow_repo_enable", "producer", "context_max_tokens"])
def test_repo_cannot_set_host_only_keys(key):
    assert is_repo_host_only_key("agentic_review", key)


def test_repo_enable_requires_host_opt_in(monkeypatch):
    assert is_repo_host_only_key("agentic_review", "enabled")
    monkeypatch.setitem(get_settings().agentic_review, "allow_repo_enable", True)
    assert not is_repo_host_only_key("agentic_review", "enabled")
    monkeypatch.setitem(get_settings().agentic_review, "allow_repo_enable", "false")
    assert is_repo_host_only_key("agentic_review", "enabled")


@pytest.fixture
def fresh_global_settings():
    snapshot = copy.deepcopy(global_settings.as_dict())
    yield
    for section in set(global_settings.as_dict()) - set(snapshot):
        global_settings.unset(section)
    for section, contents in snapshot.items():
        global_settings.unset(section)
        global_settings.set(section, copy.deepcopy(contents), merge=False)


class _Provider:
    def __init__(self, toml: bytes):
        self._toml = toml

    def get_repo_settings(self):
        return self._toml

    def is_supported(self, feature):
        return False

    def publish_comment(self, *args, **kwargs):
        pass

    def publish_persistent_comment(self, *args, **kwargs):
        pass


@pytest.mark.parametrize(("allow", "expected"), [(False, False), (True, True)])
def test_repo_toml_enable_honours_host_opt_in(fresh_global_settings, monkeypatch, allow, expected):
    toml = b"[agentic_review]\nenabled = true\ncontext_max_tokens = 999999\nproducer = 'explore'\n"
    monkeypatch.setattr(git_utils, "get_git_provider_with_context", lambda url: _Provider(toml))
    with request_cycle_context({}):
        context["settings"] = copy.deepcopy(global_settings)
        context["settings"].agentic_review.allow_repo_enable = allow
        git_utils.apply_repo_settings("https://git.example/o/r/pull-requests/1")
        section = get_settings().agentic_review
        assert section.enabled is expected
        assert section.context_max_tokens == 12000
        assert section.producer == "changed_files"
