"""Phase 0 of the agentic review: the ``agent_context`` producer, clipping, prompt block and config gates."""

import copy
from types import SimpleNamespace

import pytest
from jinja2 import StrictUndefined
from jinja2.sandbox import SandboxedEnvironment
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
    monkeypatch.setitem(get_settings().agentic_review, "producer", "bogus")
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
    variables.update(agent_context=agent_context, agent_context_begin="<<<BEGIN>>>", agent_context_end="<<<END>>>")
    # The same sandboxed, non-escaping renderer the review request uses (prompts are plain text, not HTML).
    env = SandboxedEnvironment(undefined=StrictUndefined)
    user = env.from_string(get_settings().pr_review_prompt.user).render(variables)
    system = env.from_string(get_settings().pr_review_prompt.system).render(variables)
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


async def test_context_is_kept_out_of_the_diff_budget(monkeypatch):
    """The diff is packed against a prompt without the block, so the block can never push hunks out."""
    from pr_agent.commands import pr_reviewer as reviewer_module

    seen = []

    def fit(pr, prompt_vars, *args, **kwargs):
        seen.append(prompt_vars["agent_context"])
        return dict(prompt_vars), object()

    async def stop(*args, **kwargs):
        raise _StopAfterFit

    monkeypatch.setattr(reviewer_module, "fit_related_tickets_to_prompt_budget", fit)
    monkeypatch.setattr(reviewer_module, "run_diff_preparation", stop)
    monkeypatch.setattr(agentic_context, "get_max_tokens", lambda model, **kw: 10**6)
    reviewer = reviewer_module.PRReviewer.__new__(reviewer_module.PRReviewer)
    reviewer.git_provider = SimpleNamespace(pr=None)
    reviewer.ai_handler = None
    block = agentic_context._pack_sections([agentic_context._render_section(_file("a.py", "x = 1\n"))], 10**6)
    reviewer._raw_prompt_vars = {"agent_context": block, "previous_findings": ""}
    with pytest.raises(_StopAfterFit):
        await reviewer._prepare_prediction("model")
    assert seen == [""] and reviewer.vars["agent_context"] == ""
    assert reviewer._attempt_agent_context == block  # clipped for this model, fitted per call
    assert reviewer._raw_prompt_vars["agent_context"] == block  # the raw copy is kept for the next model attempt


# --- fitting the block into each review call ---------------------------------------------------

def _block(*names, lines=1):
    files = [_file(name, "value = 1\n" * lines) for name in names]
    return agentic_context._pack_sections([agentic_context._render_section(f) for f in files], 10**6)


def _diff(*names):
    return "".join(f"\n\n## File: '{name}'\n\n@@ -1 +1 @@\n+x\n" for name in names)


class _Budget:
    """Counts a request as fixed + diff + block tokens; ``skew`` makes the model tokenizer count the block higher."""

    def __init__(self, limit, fixed=100, skew=1.0):
        self.limit, self.fixed, self.skew = limit, fixed, skew

    def input_token_limit(self, *args, **kwargs):
        return self.limit

    def fit_prompt_variable(self, variables, name, text, **kwargs):
        from pr_agent.algo.token_budget import FallbackEligibleError

        tokens = (self.fixed + agentic_context._count_tokens(variables["diff"])
                  + int(agentic_context._count_tokens(text) * self.skew))
        if tokens > self.limit:
            raise FallbackEligibleError("too big")
        return SimpleNamespace(input_tokens=tokens, optional_text=text, system_prompt="", user_prompt="")


def _fitting_reviewer(block):
    from pr_agent.commands.pr_reviewer import PRReviewer

    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.ai_handler = None
    reviewer._attempt_agent_context = block
    return reviewer


def test_fit_keeps_the_whole_block_when_there_is_room():
    block = _block("a.py", "b.py")
    assert _fitting_reviewer(block)._fit_agent_context("m", _Budget(10**6), {}, _diff("a.py", "b.py")) == block


def test_fit_keeps_only_files_in_this_call():
    """In chunked mode each chunk carries the files whose patch it holds, not the whole block."""
    reviewer = _fitting_reviewer(_block("a.py", "b.py", "c.py"))
    text = reviewer._fit_agent_context("m", _Budget(10**6), {}, _diff("b.py"))
    assert "File: b.py" in text and "File: a.py" not in text and "File: c.py" not in text
    assert reviewer._fit_agent_context("m", _Budget(10**6), {}, _diff("other.py")) == ""


@pytest.mark.parametrize("skew", [1.0, 1.6])
def test_fit_drops_whole_files_to_the_room_the_diff_leaves(skew):
    small, big = _block("small.py", lines=5), _block("big.py", lines=400)
    block = agentic_context._pack_sections(
        [*agentic_context._sections(small), *agentic_context._sections(big)], 10**6)
    diff = _diff("small.py", "big.py")
    room = agentic_context._count_tokens(small) * 2
    budget = _Budget(100 + agentic_context._count_tokens(diff) + room, skew=skew)
    text = _fitting_reviewer(block)._fit_agent_context("m", budget, {}, diff)
    assert text.startswith("Full content of changed files") and "File: small.py" in text
    assert "File: big.py" not in text  # dropped whole, never cut part-way
    budget.fit_prompt_variable({"diff": diff}, "agent_context", text)  # the exact request fits


def test_fit_returns_empty_when_the_diff_fills_the_prompt():
    diff = _diff("a.py")
    budget = _Budget(100 + agentic_context._count_tokens(diff) + 5)
    assert _fitting_reviewer(_block("a.py"))._fit_agent_context("m", budget, {}, diff) == ""
    # A diff that does not fit on its own is the caller's failure to report, not this helper's.
    assert _fitting_reviewer(_block("a.py"))._fit_agent_context("m", _Budget(10), {}, diff) == ""


def test_fit_keeps_explorer_notes_whole_across_chunks_and_cuts_at_lines():
    notes = "Notes from a read-only exploration:\n\n" + "\n".join(f"- fact {i} `x.py:{i}`" for i in range(300))
    reviewer = _fitting_reviewer(notes)
    assert reviewer._fit_agent_context("m", _Budget(10**6), {}, _diff("unrelated.py")) == notes
    diff = _diff("a.py")
    clipped = reviewer._fit_agent_context("m", _Budget(100 + agentic_context._count_tokens(diff) + 200), {}, diff)
    assert clipped and len(clipped) < len(notes)
    assert clipped.splitlines()[-2].startswith("- fact") and clipped.endswith("...(truncated)")


@pytest.mark.parametrize("room", [0, 60, 10**5])
def test_fit_with_the_real_review_prompt_and_budget(room):
    """With the real templates and request counting, the diff always fits whole and the block takes what is left."""
    from pr_agent.algo.token_budget import AttemptTokenBudget
    from pr_agent.commands.pr_reviewer import OUTPUT_BUFFER_TOKENS_HARD_THRESHOLD
    from tests.unittest.test_pr_reviewer_prompt_contract import _referenced_variables

    prompts = get_settings().pr_review_prompt
    handler = SimpleNamespace(system=prompts.system, user=prompts.user,
                              count_tokens=lambda text, force_accurate=False: agentic_context._count_tokens(text))
    variables = dict.fromkeys(_referenced_variables("system") | _referenced_variables("user"), "")
    variables.update(agent_context="", previous_findings=[], num_max_findings=3, related_tickets=[],
                     related_tickets_omitted=0, agent_context_begin="<<<B>>>", agent_context_end="<<<E>>>")
    diff = _diff("small.py", "big.py") * 20
    small, big = _block("small.py", lines=3), _block("big.py", lines=300)
    block = agentic_context._pack_sections([*agentic_context._sections(small), *agentic_context._sections(big)],
                                           10**6)
    fit_kwargs = {"ai_handler": None, "default_output_tokens": OUTPUT_BUFFER_TOKENS_HARD_THRESHOLD,
                  "preserve_minimum": True, "require_full_text": True}
    probe = AttemptTokenBudget("m", handler, handler, 10**7)
    diff_only = probe.fit_prompt_variable(variables, "diff", diff, **fit_kwargs).input_tokens
    with_small = probe.fit_prompt_variable(dict(variables, diff=diff), "agent_context",
                                           agentic_context._pack_sections(agentic_context._sections(small), 10**6),
                                           **fit_kwargs).input_tokens
    window = diff_only + OUTPUT_BUFFER_TOKENS_HARD_THRESHOLD + room
    if room == 60:
        window += with_small - diff_only  # room for the small file, never for the big one
    budget = AttemptTokenBudget("m", handler, handler, window)

    text = _fitting_reviewer(block)._fit_agent_context("m", budget, variables, diff)

    fitted = budget.fit_prompt_variable(dict(variables, agent_context=text), "diff", diff, **fit_kwargs)
    assert fitted.optional_text == diff  # the diff is never what gives way
    if room == 0:
        assert text == ""
    elif room == 60:
        assert "File: small.py" in text and "File: big.py" not in text
    else:
        assert text == block
    assert ("<<<B>>>" in fitted.user_prompt) == bool(text)


async def test_prediction_sends_the_fitted_block(monkeypatch):
    """_get_prediction fits the block per call and sends it with the diff."""
    from pr_agent.commands.pr_reviewer import PRReviewer

    reviewer = _fitting_reviewer(_block("a.py", "b.py"))
    reviewer.vars = {"agent_context": "", "diff": ""}
    reviewer.patches_diff = _diff("a.py")
    sent = {}

    class Budget(_Budget):
        def fit_prompt_variable(self, variables, name, text, **kwargs):
            fitted = super().fit_prompt_variable(dict(variables, diff=variables.get("diff") or text), name, text)
            if name == "diff":
                sent["context"] = variables["agent_context"]
            return fitted

    async def completion(**kwargs):
        return "review", "stop"

    monkeypatch.setattr(PRReviewer, "_review_attempt_budget", lambda self, model: Budget(10**6))
    reviewer.ai_handler = SimpleNamespace(chat_completion=completion)
    assert await reviewer._get_prediction("m") == "review"
    assert "File: a.py" in sent["context"] and "File: b.py" not in sent["context"]
    assert reviewer.vars["agent_context"] == ""  # shared state is not mutated per call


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
