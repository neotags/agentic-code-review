import asyncio
import base64
import json
import time

import litellm
import pytest
from dynaconf import Dynaconf
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from pr_agent.algo.agentic import loop
from pr_agent.config_security import is_repo_host_only_key
from pr_agent.telemetry import llm_tracing
from pr_agent.telemetry.registry import provider_registry


def _settings(**llm_tracing_keys):
    settings = Dynaconf()
    settings.set("LLM_TRACING", llm_tracing_keys)
    return settings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("LANGFUSE_HOST", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "OPENOBSERVE_URL",
                 "OPENOBSERVE_ORG", "OPENOBSERVE_STREAM", "OPENOBSERVE_USER", "OPENOBSERVE_PASSWORD"):
        monkeypatch.delenv(name, raising=False)


def _basic(user, password):
    return "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()


@pytest.mark.parametrize("backend", ["", None, "bogus"])
def test_disabled_or_invalid_backend_yields_no_config(backend):
    assert llm_tracing.load_llm_tracing_config(_settings(backend=backend)) is None


def test_langfuse_without_keys_is_disabled():
    assert llm_tracing.load_llm_tracing_config(_settings(backend="langfuse")) is None


def test_langfuse_target_from_settings():
    config = llm_tracing.load_llm_tracing_config(_settings(
        backend=" Langfuse ", langfuse_host="langfuse.example.com/", langfuse_public_key="pk", langfuse_secret_key="sk",
    ))
    assert config.backend == "langfuse"
    assert config.endpoint == "https://langfuse.example.com/api/public/otel/v1/traces"
    assert config.headers == {"Authorization": _basic("pk", "sk"), "x-langfuse-ingestion-version": "4"}


def test_langfuse_keys_fall_back_to_environment(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-env")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-env")
    config = llm_tracing.load_llm_tracing_config(_settings(backend="langfuse"))
    assert config.endpoint == "https://cloud.langfuse.com/api/public/otel/v1/traces"
    assert config.headers["Authorization"] == _basic("pk-env", "sk-env")


def test_openobserve_target():
    config = llm_tracing.load_llm_tracing_config(_settings(
        backend="openobserve", openobserve_url="http://o2:5080/", openobserve_org="team",
        openobserve_stream="llm", openobserve_user="me@example.com", openobserve_password="pw", timeout="7",
    ))
    assert config.endpoint == "http://o2:5080/api/team/v1/traces"
    assert config.headers == {"Authorization": _basic("me@example.com", "pw"), "stream-name": "llm"}
    assert config.timeout == 7


def test_openobserve_without_credentials_is_disabled():
    assert llm_tracing.load_llm_tracing_config(_settings(backend="openobserve", openobserve_url="http://o2")) is None


def test_section_is_host_only():
    assert is_repo_host_only_key("llm_tracing", "backend")
    assert is_repo_host_only_key("llm_tracing", "include_pr_url")


def test_spans_are_no_ops_when_disabled(monkeypatch):
    monkeypatch.setattr(llm_tracing, "_tracing_state", lambda: None)
    with llm_tracing.command_trace("review", "https://x/pull/1") as span:
        assert span is None
        with llm_tracing.trace_span("tool read_file") as child:
            assert child is None
        assert llm_tracing.litellm_trace_metadata() == {}


@pytest.fixture(params=["openobserve", "langfuse"])
def traced(request, monkeypatch):
    """Turn on LLM tracing against an in-memory exporter, with LiteLLM's logger registered on the same provider."""
    exporter = InMemorySpanExporter()
    config = llm_tracing.LLMTracingConfig(
        backend=request.param, endpoint="http://unused", headers={}, service_name="pr-agent", environment="test",
        timeout=1, include_pr_url=True,
    )
    monkeypatch.setattr(llm_tracing, "load_llm_tracing_config", lambda settings=None: config)
    monkeypatch.setattr(llm_tracing, "_create_exporter", lambda config: exporter)
    # LiteLLM keeps one logger per class for the process, so a logger left by an earlier test would swallow this one.
    for name in ("callbacks", "success_callback", "failure_callback", "_async_success_callback",
                 "_async_failure_callback", "input_callback"):
        monkeypatch.setattr(litellm, name, [])
    llm_tracing._tracing_state.cache_clear()
    registered = len(provider_registry)
    yield exporter
    llm_tracing._tracing_state.cache_clear()
    del provider_registry._providers[registered:]


def _flush():
    provider_registry.flush_all(1000)


def test_command_trace_is_a_new_root_with_trace_attributes(traced):
    with llm_tracing.command_trace("review", "https://github.com/o/r/pull/1", "github") as root:
        with llm_tracing.trace_span("tool read_file", observation_type="tool") as child:
            assert llm_tracing.litellm_trace_metadata() == {"litellm_parent_otel_span": child}
        llm_tracing.mark_span_failed(root, "command_execution_failed")
    _flush()
    spans = {span.name: span for span in traced.get_finished_spans()}
    root_span, tool_span = spans["pr_agent review"], spans["tool read_file"]
    assert root_span.parent is None
    assert tool_span.parent.span_id == root_span.context.span_id
    assert root_span.attributes["langfuse.session.id"] == "https://github.com/o/r/pull/1"
    assert root_span.attributes["langfuse.trace.name"] == "review"
    assert tuple(root_span.attributes["langfuse.trace.tags"]) == ("review", "github")
    assert tool_span.attributes["langfuse.observation.type"] == "tool"
    assert root_span.attributes["error.type"] == "command_execution_failed"
    expected = "LangfuseOtelLogger" if llm_tracing.load_llm_tracing_config().backend == "langfuse" else "OpenTelemetry"
    assert [type(cb).__name__ for cb in litellm.callbacks] == [expected]


def test_pr_url_is_left_out_when_disabled(traced, monkeypatch):
    config = llm_tracing.load_llm_tracing_config()
    without_url = llm_tracing.LLMTracingConfig(**{**config.__dict__, "include_pr_url": False})
    monkeypatch.setattr(llm_tracing, "load_llm_tracing_config", lambda settings=None: without_url)
    llm_tracing._tracing_state.cache_clear()
    with llm_tracing.command_trace("describe", "https://github.com/o/r/pull/1"):
        pass
    _flush()
    (span,) = traced.get_finished_spans()
    assert not any("pr_url" in key or "session" in key for key in span.attributes)


async def test_litellm_generation_nests_under_the_command(traced):
    llm_tracing.llm_tracing_enabled()
    with llm_tracing.command_trace("review", "https://github.com/o/r/pull/2", "github") as root:
        await litellm.acompletion(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], mock_response="hello",
            metadata=llm_tracing.litellm_trace_metadata(),
        )
    # LiteLLM logs the call from a task it schedules after the completion returns.
    for _ in range(50):
        _flush()
        if len(traced.get_finished_spans()) >= 2:
            break
        await asyncio.sleep(0.05)
    spans = traced.get_finished_spans()
    generations = [span for span in spans if span.name != "pr_agent review"]
    assert generations, [span.name for span in spans]
    assert all(span.context.trace_id == root.get_span_context().trace_id for span in generations)
    assert any(span.parent and span.parent.span_id == root.get_span_context().span_id for span in generations)
    if llm_tracing.load_llm_tracing_config().backend == "langfuse":
        assert any(span.attributes.get("langfuse.observation.type") == "generation" for span in generations)


class _Registry:
    tools = {"read_file": object()}

    def schemas(self):
        return []

    async def dispatch(self, call):
        return "file content"


class _Response:
    def __init__(self, tool_calls, content=""):
        self.tool_calls = tool_calls
        self.content = content
        self.usage = {"prompt_tokens": 10, "completion_tokens": 5}
        self.message = {"role": "assistant", "content": content}


class _Handler:
    def __init__(self):
        self.calls = 0

    async def chat_completion_with_tools(self, model, messages, tools):
        self.calls += 1
        if self.calls == 1:
            return _Response([{"id": "1", "function": {"name": "read_file", "arguments": "{}"}},
                              {"id": "2", "function": {"name": "../../etc", "arguments": "{}"}}])
        return _Response([], "notes")


async def test_explorer_and_tool_calls_are_spans(traced):
    budget = loop.Budget(max_iterations=5, max_total_tokens=10_000, deadline=time.monotonic() + 600)
    with llm_tracing.command_trace("review", ""):
        result = await loop.explore(_Handler(), "m", "sys", "user", _Registry(), budget)
    assert result.notes == "notes"
    _flush()
    spans = {span.name: span for span in traced.get_finished_spans()}
    explore_span = spans["agentic_review.explore"]
    assert spans["tool read_file"].parent.span_id == explore_span.context.span_id
    assert "tool unknown" in spans  # a model-supplied name never becomes a span name
    assert explore_span.attributes["pr_agent.agentic.tool_calls"] == 2
    assert explore_span.attributes["gen_ai.usage.input_tokens"] == 20


async def test_failing_spans_export_no_exception_text(traced):
    """The SDK puts "<type>: <message>" in a span's status description unless told not to; messages can carry
    request content."""
    secret = "failed to fetch https://github.com/org/private-repo/pull/7"
    with pytest.raises(RuntimeError):
        with llm_tracing.command_trace("review", "") as root:
            with llm_tracing.trace_span("agentic_review.explore", "agent"):
                raise RuntimeError(secret)
    del root
    _flush()
    spans = traced.get_finished_spans()
    assert {span.name for span in spans} == {"pr_agent review", "agentic_review.explore"}
    for span in spans:
        assert span.status.status_code is StatusCode.ERROR
        assert span.attributes["error.type"] == "RuntimeError"
        assert span.status.description is None
        assert span.events == ()
        assert secret not in repr(span.attributes)


async def test_message_logging_off_strips_prompt_and_response(traced, monkeypatch):
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    llm_tracing.llm_tracing_enabled()
    with llm_tracing.command_trace("review", "https://github.com/o/r/pull/3"):
        await litellm.acompletion(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "SECRET-DIFF"}], mock_response="SECRET-REPLY",
            metadata=llm_tracing.litellm_trace_metadata(),
        )
    for _ in range(100):
        _flush()
        if any(span.name != "pr_agent review" for span in traced.get_finished_spans()):
            break
        await asyncio.sleep(0.1)
    spans = traced.get_finished_spans()
    assert any(span.name != "pr_agent review" for span in spans), "no LLM span was exported"
    exported = repr([(span.attributes, span.events) for span in spans])
    assert "SECRET-DIFF" not in exported
    assert "SECRET-REPLY" not in exported


def test_environment_fallbacks_apply_with_the_packaged_defaults(monkeypatch):
    """configuration.toml leaves host, org and stream empty so the standard environment variables are honoured."""
    from pr_agent.config_loader import global_settings

    monkeypatch.setenv("LANGFUSE_HOST", "https://langfuse.internal")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    monkeypatch.setenv("OPENOBSERVE_URL", "https://o2.internal")
    monkeypatch.setenv("OPENOBSERVE_ORG", "team")
    monkeypatch.setenv("OPENOBSERVE_STREAM", "llm")
    monkeypatch.setenv("OPENOBSERVE_USER", "u")
    monkeypatch.setenv("OPENOBSERVE_PASSWORD", "p")
    monkeypatch.setitem(global_settings.llm_tracing, "backend", "langfuse")
    assert llm_tracing.load_llm_tracing_config().endpoint == "https://langfuse.internal/api/public/otel/v1/traces"
    monkeypatch.setitem(global_settings.llm_tracing, "backend", "openobserve")
    config = llm_tracing.load_llm_tracing_config()
    assert config.endpoint == "https://o2.internal/api/team/v1/traces"
    assert config.headers["stream-name"] == "llm"


@pytest.mark.parametrize("setting", ["LITELLM.SUCCESS_CALLBACK", "LITELLM.FAILURE_CALLBACK"])
def test_duplicate_callback_in_settings_warns(traced, monkeypatch, setting):
    """The handler assigns litellm.success_callback only after the first command span opens."""
    from pr_agent.config_loader import global_settings

    messages = []
    sink = llm_tracing.get_logger().add(lambda message: messages.append(message.record["message"]))
    monkeypatch.setitem(global_settings, setting, ["otel", "langfuse_otel"])
    try:
        llm_tracing.llm_tracing_enabled()
    finally:
        llm_tracing.get_logger().remove(sink)
    assert any("exported twice" in message for message in messages)


@pytest.mark.parametrize("pr_url, project", [
    ("https://gitlab.bitdeer.vip/AICloud/mods/neocloud-sre/sre-gitops/-/merge_requests/701",
     "AICloud/mods/neocloud-sre/sre-gitops"),
    ("https://github.com/neotags/agentic-code-review/pull/6", "neotags/agentic-code-review"),
    ("https://bitbucket.org/ws/repo/pull-requests/3", "ws/repo"),
    ("https://example.com/plain", "plain"),
])
def test_project_path(pr_url, project):
    assert llm_tracing._project_path(pr_url) == project


def test_root_span_carries_user_first_message_and_run_totals(traced):
    from decimal import Decimal

    from pr_agent.algo.run_details import init_run_details

    pr_url = "https://gitlab.bitdeer.vip/AICloud/mods/neocloud-sre/sre-gitops/-/merge_requests/701"
    with llm_tracing.command_trace("review", pr_url, "gitlab"):
        details = init_run_details()
        details.prompt_tokens, details.completion_tokens, details.total_tokens = 192_000, 5_600, 197_600
        details.total_cost_usd, details.known_cost_call_count = Decimal("1.25"), 2
        details.model_used = "openai/claude-opus"
    _flush()
    (span,) = traced.get_finished_spans()
    attrs = span.attributes
    assert attrs["user.id"] == "AICloud/mods/neocloud-sre/sre-gitops"
    assert json.loads(attrs["gen_ai.input.messages"]) == [
        {"role": "user", "parts": [{"type": "text", "content": f"/review {pr_url}"}]}]
    assert attrs["gen_ai.usage.input_tokens"] == 192_000
    assert attrs["gen_ai.usage.output_tokens"] == 5_600
    assert attrs["gen_ai.usage.total_tokens"] == 197_600
    assert attrs["gen_ai.usage.cost"] == 1.25
    assert attrs["gen_ai.request.model"] == "openai/claude-opus"


def test_user_and_url_are_left_out_without_include_pr_url(traced, monkeypatch):
    config = llm_tracing.load_llm_tracing_config()
    monkeypatch.setattr(llm_tracing, "load_llm_tracing_config", lambda settings=None: llm_tracing.LLMTracingConfig(
        **{**config.__dict__, "include_pr_url": False}))
    llm_tracing._tracing_state.cache_clear()
    with llm_tracing.command_trace("review", "https://gitlab.example/g/r/-/merge_requests/1"):
        pass
    _flush()
    (span,) = traced.get_finished_spans()
    assert "user.id" not in span.attributes
    assert json.loads(span.attributes["gen_ai.input.messages"])[0]["parts"][0]["content"] == "/review"
