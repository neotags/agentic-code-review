"""LLM traces for Langfuse or OpenObserve, configured by the host's ``[llm_tracing]`` section.

One OTLP/HTTP tracer provider, owned by pr-agent, carries every span of a traced command: a root span per
command, the agentic explorer and its tool calls (``trace_span``), and the LiteLLM generation spans, because
LiteLLM's OpenTelemetry logger is registered with this same provider. A command is therefore one trace in the
backend, with its model calls nested under it.

Everything here reads the process-wide ``global_settings`` (the callback and provider are process globals) and
fails open: a tracing error is logged and the command runs untraced.
"""

import base64
import contextlib
import functools
import json
import os
from dataclasses import dataclass
from urllib.parse import urlparse

from opentelemetry import context as otel_context
from opentelemetry import trace

from pr_agent.log import get_logger

BACKEND_LANGFUSE = "langfuse"
BACKEND_OPENOBSERVE = "openobserve"
VALID_BACKENDS = {BACKEND_LANGFUSE, BACKEND_OPENOBSERVE}
DEFAULT_LANGFUSE_HOST = "https://cloud.langfuse.com"
# Selects Langfuse's v4 OTel ingestion path, as LiteLLM's own langfuse_otel integration does.
LANGFUSE_INGESTION_VERSION_HEADER = "x-langfuse-ingestion-version"
LANGFUSE_INGESTION_VERSION = "4"
TRACER_NAME = "pr_agent.llm"


@dataclass(frozen=True)
class LLMTracingConfig:
    backend: str
    endpoint: str  # full OTLP/HTTP traces URL
    headers: dict
    service_name: str
    environment: str
    timeout: int
    include_pr_url: bool


def _setting(settings, key: str, env: str | None = None, default=""):
    value = settings.get(key, None)
    if value in (None, "") and env:
        value = os.environ.get(env)
    return default if value in (None, "") else value


def _basic_auth(user: str, password: str) -> str:
    return "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()


def _langfuse_target(settings) -> tuple[str, dict] | None:
    host = str(_setting(settings, "LLM_TRACING.LANGFUSE_HOST", "LANGFUSE_HOST", DEFAULT_LANGFUSE_HOST)).strip()
    public_key = str(_setting(settings, "LLM_TRACING.LANGFUSE_PUBLIC_KEY", "LANGFUSE_PUBLIC_KEY")).strip()
    secret_key = str(_setting(settings, "LLM_TRACING.LANGFUSE_SECRET_KEY", "LANGFUSE_SECRET_KEY")).strip()
    if not (public_key and secret_key):
        get_logger().warning("LLM_TRACING.BACKEND is 'langfuse' but the Langfuse public/secret key is not set; "
                             "LLM tracing disabled.")
        return None
    if not host.startswith(("http://", "https://")):
        host = f"https://{host}"
    headers = {
        "Authorization": _basic_auth(public_key, secret_key),
        LANGFUSE_INGESTION_VERSION_HEADER: LANGFUSE_INGESTION_VERSION,
    }
    return f"{host.rstrip('/')}/api/public/otel/v1/traces", headers


def _openobserve_target(settings) -> tuple[str, dict] | None:
    url = str(_setting(settings, "LLM_TRACING.OPENOBSERVE_URL", "OPENOBSERVE_URL")).strip()
    org = str(_setting(settings, "LLM_TRACING.OPENOBSERVE_ORG", "OPENOBSERVE_ORG", "default")).strip().strip("/")
    stream = str(_setting(settings, "LLM_TRACING.OPENOBSERVE_STREAM", "OPENOBSERVE_STREAM", "default")).strip()
    user = str(_setting(settings, "LLM_TRACING.OPENOBSERVE_USER", "OPENOBSERVE_USER")).strip()
    password = str(_setting(settings, "LLM_TRACING.OPENOBSERVE_PASSWORD", "OPENOBSERVE_PASSWORD")).strip()
    if not (url and user and password):
        get_logger().warning("LLM_TRACING.BACKEND is 'openobserve' but the OpenObserve URL, user or password is "
                             "not set; LLM tracing disabled.")
        return None
    if not url.startswith(("http://", "https://")):
        url = f"https://{url}"
    headers = {"Authorization": _basic_auth(user, password), "stream-name": stream}
    return f"{url.rstrip('/')}/api/{org}/v1/traces", headers


def load_llm_tracing_config(settings=None) -> LLMTracingConfig | None:
    """Return the validated configuration, or None when LLM tracing is off or incomplete."""
    from pr_agent.algo.setting_utils import _as_bool_setting
    from pr_agent.config_loader import global_settings

    settings = settings if settings is not None else global_settings
    backend = str(settings.get("LLM_TRACING.BACKEND", "") or "").strip().lower()
    if not backend:
        return None
    if backend not in VALID_BACKENDS:
        get_logger().warning(f"Invalid LLM_TRACING.BACKEND '{backend}'. Valid options are: "
                             f"{', '.join(sorted(VALID_BACKENDS))}. LLM tracing disabled.")
        return None
    target = _langfuse_target(settings) if backend == BACKEND_LANGFUSE else _openobserve_target(settings)
    if target is None:
        return None
    endpoint, headers = target
    try:
        timeout = max(int(settings.get("LLM_TRACING.TIMEOUT", 5)), 1)
    except (TypeError, ValueError):
        timeout = 5
    return LLMTracingConfig(
        backend=backend,
        endpoint=endpoint,
        headers=headers,
        service_name=str(settings.get("LLM_TRACING.SERVICE_NAME", "pr-agent") or "pr-agent"),
        environment=str(settings.get("LLM_TRACING.ENVIRONMENT", "") or ""),
        timeout=timeout,
        include_pr_url=_as_bool_setting(settings.get("LLM_TRACING.INCLUDE_PR_URL", True), default=True,
                                        setting_name="LLM_TRACING.INCLUDE_PR_URL"),
    )


@functools.lru_cache(maxsize=1)
def _tracing_state():
    """Build the tracer provider and register LiteLLM's logger with it, once per process.

    Returns ``(config, tracer)`` or None when tracing is off or failed to start.
    """
    config = load_llm_tracing_config()
    if config is None:
        return None
    try:
        from opentelemetry.sdk.resources import DEPLOYMENT_ENVIRONMENT, SERVICE_NAME, SERVICE_VERSION, Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        from pr_agent.algo.run_output import get_version
        from pr_agent.telemetry.registry import provider_registry
        from pr_agent.telemetry.shutdown import register_shutdown_handler

        attributes = {SERVICE_NAME: config.service_name, SERVICE_VERSION: get_version()}
        if config.environment:
            attributes[DEPLOYMENT_ENVIRONMENT] = config.environment
        # Local provider, never the process-global one: a host application embedding pr-agent keeps its own.
        provider = TracerProvider(resource=Resource.create(attributes))
        provider.add_span_processor(BatchSpanProcessor(_create_exporter(config)))
        provider_registry.register(provider)
        register_shutdown_handler()
        _register_litellm_logger(config, provider)
        get_logger().info(f"LLM tracing enabled ({config.backend})")
        return config, provider.get_tracer(TRACER_NAME)
    except Exception as e:
        get_logger().warning(f"Failed to initialize LLM tracing (continuing untraced): {e}")
        return None


def _create_exporter(config: LLMTracingConfig):
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    return OTLPSpanExporter(endpoint=config.endpoint, headers=config.headers, timeout=config.timeout)


def _register_litellm_logger(config: LLMTracingConfig, provider) -> None:
    import litellm

    if config.backend == BACKEND_LANGFUSE:
        from litellm.integrations.langfuse.langfuse_otel import LangfuseOtelLogger as logger_class
        duplicate = "langfuse_otel"
    else:
        from litellm.integrations.opentelemetry import OpenTelemetry as logger_class
        duplicate = "otel"
    from litellm.integrations.opentelemetry import OpenTelemetryConfig

    # The handler assigns litellm.success_callback from the settings only after the first command span opens,
    # so look at the configured lists as well as the LiteLLM globals.
    from pr_agent.algo.setting_utils import normalize_setting_list
    from pr_agent.config_loader import global_settings
    configured = [name for key in ("LITELLM.SUCCESS_CALLBACK", "LITELLM.FAILURE_CALLBACK", "LITELLM.CALLBACKS")
                  for name in normalize_setting_list(global_settings.get(key, None) or [])]
    registered = [*(litellm.success_callback or []), *(litellm.failure_callback or []),
                  *(litellm.callbacks or []), *configured]
    if duplicate in registered:
        get_logger().warning(f"LiteLLM callback '{duplicate}' is also configured; with LLM_TRACING.BACKEND set, "
                             f"each LLM call is exported twice. Remove it from litellm.success/failure_callback.")
    # The exporter lives on the provider, so LiteLLM's config only names the service; ignore_context_propagation
    # stays off so generations nest under the active command span.
    otel_config = OpenTelemetryConfig(exporter="console", service_name=config.service_name,
                                      deployment_environment=config.environment or None,
                                      ignore_context_propagation=False)
    callback_name = "langfuse_otel" if config.backend == BACKEND_LANGFUSE else "otel"
    llm_logger = logger_class(config=otel_config, callback_name=callback_name, tracer_provider=provider)
    litellm.callbacks = [*(litellm.callbacks or []), llm_logger]


def llm_tracing_enabled() -> bool:
    return _tracing_state() is not None


def _tracer():
    state = _tracing_state()
    return state[1] if state else None


_PR_PATH_MARKERS = ("/-/merge_requests/", "/merge_requests/", "/pull-requests/", "/pullrequest/", "/pull/")


def _project_path(pr_url: str) -> str:
    """The repository path of a PR/MR URL, e.g. ``group/sub/repo``; "" when the URL has none."""
    path = urlparse(pr_url).path.strip("/")
    for marker in _PR_PATH_MARKERS:
        index = f"/{path}".find(marker)
        if index > 0:
            return path[:index - 1][:200]
    return path[:200]


def _record_run_totals(span) -> None:
    """Put the command's token, cost and model totals on the root span, where session views read them."""
    from pr_agent.algo.run_details import get_run_details

    details = get_run_details()
    if details is None or not span.is_recording():
        return
    for key, value in (
        ("gen_ai.usage.input_tokens", details.prompt_tokens),
        ("gen_ai.usage.output_tokens", details.completion_tokens),
        ("gen_ai.usage.total_tokens", details.total_tokens),
    ):
        if value:
            span.set_attribute(key, int(value))
    if details.known_cost_call_count:
        span.set_attribute("gen_ai.usage.cost", float(details.total_cost_usd))
    if details.model_used:
        span.set_attribute("gen_ai.request.model", details.model_used)


@contextlib.contextmanager
def command_trace(command: str, pr_url: str, git_provider: str = ""):
    """Open the root span of one command's trace; a no-op when LLM tracing is off.

    The span starts a new trace even inside pr-agent's own ``[otel]`` command span, which another backend
    receives, so the LLM backend never shows a trace whose root it does not have. A span link keeps the two
    traces joinable.
    """
    state = _tracing_state()
    if state is None:
        yield None
        return
    config, tracer = state
    try:
        outer = trace.get_current_span().get_span_context()
        links = [trace.Link(outer)] if outer.is_valid else None
        attributes = {
            "pr_agent.command": command,
            "langfuse.trace.name": command,
            "langfuse.observation.type": "agent",
            "langfuse.trace.tags": [tag for tag in (command, git_provider) if tag],
        }
        if git_provider:
            attributes["vcs.provider.name"] = git_provider
        # The first message is the invocation, never the prompt (the diff): it stays when message logging is off.
        invocation = f"/{command} {pr_url}" if config.include_pr_url and pr_url else f"/{command}"
        attributes["gen_ai.input.messages"] = json.dumps(
            [{"role": "user", "parts": [{"type": "text", "content": invocation}]}])
        if config.include_pr_url and pr_url:
            attributes.update({"pr_agent.pr_url": pr_url, "session.id": pr_url, "langfuse.session.id": pr_url})
            if project := _project_path(pr_url):
                # Session views group by user; the repository is the adopter this deployment can name cheaply.
                attributes.update({"user.id": project, "langfuse.user.id": project})
        span_cm = tracer.start_as_current_span(f"pr_agent {command}", context=otel_context.Context(), links=links,
                                               attributes=attributes, record_exception=False,
                                               set_status_on_exception=False)
    except Exception as e:
        get_logger().debug(f"LLM tracing: failed to open the command span: {e}")
        yield None
        return
    with span_cm as span:
        try:
            yield span
        except BaseException as e:
            mark_span_failed(span, type(e).__name__)
            raise
        finally:
            _record_run_totals(span)


@contextlib.contextmanager
def trace_span(name: str, observation_type: str = "span", attributes: dict | None = None):
    """Open a child span of the active command trace; a no-op when LLM tracing is off.

    ``observation_type`` is Langfuse's observation type (span, agent, tool, ...); other backends ignore it.
    """
    tracer = _tracer()
    if tracer is None:
        yield None
        return
    with tracer.start_as_current_span(
        name, attributes={"langfuse.observation.type": observation_type, **(attributes or {})},
        record_exception=False, set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except BaseException as e:
            # The SDK's own status would carry the exception message; record only the type.
            mark_span_failed(span, type(e).__name__)
            raise


def litellm_trace_metadata() -> dict:
    """Metadata that ties one LiteLLM call to the active command trace, or {} when there is none.

    The parent is passed explicitly rather than read from the context when LiteLLM's callback runs: then
    LiteLLM always creates its own generation span instead of writing onto the parent.
    """
    if not llm_tracing_enabled():
        return {}
    span = trace.get_current_span()
    if not span.get_span_context().is_valid:
        return {}
    return {"litellm_parent_otel_span": span}


def mark_span_failed(span, error_type: str) -> None:
    """Mark a span failed with a bounded error type only: exception messages can carry request content."""
    if span is None:
        return
    from opentelemetry.trace import Status, StatusCode
    span.set_status(Status(StatusCode.ERROR))
    span.set_attribute("error.type", error_type)
