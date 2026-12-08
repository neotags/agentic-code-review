"""Native tool-calling path of LiteLLMAIHandler (design/agentic_code_review.md, phase 1)."""

from unittest.mock import AsyncMock, patch

import litellm
import openai
import pytest
from litellm.types.utils import ChatCompletionDeltaToolCall, Delta, Function, ModelResponseStream, StreamingChoices

import pr_agent.algo.ai_handlers.litellm_ai_handler as litellm_handler
from pr_agent.algo.ai_handlers.base_ai_handler import BaseAiHandler
from pr_agent.algo.ai_handlers.tool_calling import ToolCompletion, ToolsUnsupportedError
from tests.unittest import test_litellm_chat_completion_core as chat_core
from tests.unittest.test_litellm_chat_completion_core import FakeSettings

# The core suite's autouse fixture keeps the host's AWS credentials out of every test here too.
isolate_aws_environment = chat_core.isolate_aws_environment

TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
MESSAGES = [{"role": "system", "content": "explore"}, {"role": "user", "content": "PR"}]


def _tool_call_response(content=None, tool_calls=None, finish_reason="tool_calls"):
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return litellm.ModelResponse(
        choices=[{"index": 0, "message": message, "finish_reason": finish_reason}],
        usage={"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    )


CALL = {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}


@pytest.fixture
def handler(monkeypatch):
    monkeypatch.setattr(litellm_handler, "get_settings", FakeSettings)
    return litellm_handler.LiteLLMAIHandler()


async def test_tool_call_with_empty_content_is_accepted(handler):
    with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = _tool_call_response(tool_calls=[CALL])
        result = await handler.chat_completion_with_tools("gpt-4o", MESSAGES, TOOLS)

    assert isinstance(result, ToolCompletion)
    assert result.tool_calls == [CALL]
    assert result.finish_reason == "tool_calls"
    assert result.usage == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    sent = mock_call.call_args.kwargs
    assert sent["messages"] == MESSAGES
    assert sent["tools"] == TOOLS
    assert sent["num_retries"] == 0  # shared request construction still applies


@pytest.mark.parametrize("messages", (MESSAGES, MESSAGES[1:]))
async def test_tool_turns_carry_protected_system_instructions(handler, monkeypatch, messages):
    """The tool history replaces the built request messages, so it must still carry the host's instructions."""
    from pr_agent.algo import instruction_context

    monkeypatch.setattr(instruction_context, "get_protected_system_instructions", lambda: "HOST RULES")
    with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = _tool_call_response(tool_calls=[CALL])
        await handler.chat_completion_with_tools("gpt-4o", list(messages), TOOLS)

    sent = mock_call.call_args.kwargs["messages"]
    system = [m["content"] for m in sent if m["role"] == "system"]
    assert len(system) == 1 and system[0].endswith("HOST RULES")
    assert sent[-1] == {"role": "user", "content": "PR"}
    assert MESSAGES[0] == {"role": "system", "content": "explore"}  # the caller's history is not mutated


async def test_final_turn_without_tools_returns_text(handler):
    with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = _tool_call_response(content="notes", finish_reason="stop")
        result = await handler.chat_completion_with_tools("gpt-4o", MESSAGES, None)

    assert result.content == "notes" and result.tool_calls == []
    assert "tools" not in mock_call.call_args.kwargs


async def test_classic_path_still_rejects_empty_content(handler, monkeypatch):
    monkeypatch.setattr(litellm_handler, "MODEL_RETRIES", 1, raising=False)
    with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = _tool_call_response(tool_calls=[CALL])
        with pytest.raises(openai.APIError):
            await handler.chat_completion(model="gpt-4o", system="sys", user="usr")


async def test_tool_response_with_neither_content_nor_calls_is_an_error(handler):
    with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = _tool_call_response(content="  ", finish_reason="stop")
        with pytest.raises(openai.APIError):
            await handler.chat_completion_with_tools("gpt-4o", MESSAGES, TOOLS)


def _chunk(delta, finish=None):
    return ModelResponseStream(
        id="x", created=1, model="gpt-4o",
        choices=[StreamingChoices(index=0, delta=delta, finish_reason=finish)],
    )


async def test_streaming_keeps_tool_call_deltas(handler):
    chunks = [
        _chunk(Delta(role="assistant", content=None, tool_calls=[ChatCompletionDeltaToolCall(
            index=0, id="call_1", type="function", function=Function(name="read_file", arguments=""))])),
        _chunk(Delta(content=None, tool_calls=[ChatCompletionDeltaToolCall(
            index=0, function=Function(arguments='{"path": '))])),
        _chunk(Delta(content=None, tool_calls=[ChatCompletionDeltaToolCall(
            index=0, function=Function(arguments='"a.py"}'))])),
        _chunk(Delta(content=None), finish="tool_calls"),
    ]

    async def stream():
        for chunk in chunks:
            yield chunk

    handler.streaming_required_models = ["gpt-4o"]
    with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as mock_call:
        mock_call.side_effect = lambda **_: stream()
        result = await handler.chat_completion_with_tools("gpt-4o", MESSAGES, TOOLS)

    assert mock_call.call_args.kwargs["stream"] is True
    assert result.tool_calls == [CALL]


@pytest.mark.parametrize(("mode", "litellm_says", "expected"), [
    ("off", True, False), ("on", False, True), ("auto", True, True), ("auto", False, False),
])
def test_supports_tools_modes(handler, monkeypatch, mode, litellm_says, expected):
    monkeypatch.setattr(litellm, "supports_function_calling", lambda **_: litellm_says)
    assert handler.supports_tools("gpt-4o", mode) is expected


def test_supports_tools_auto_unknown_model_is_false(handler, monkeypatch):
    def unknown(**_):
        raise Exception("unknown model")

    monkeypatch.setattr(litellm, "supports_function_calling", unknown)
    assert handler.supports_tools("openai/zai-org/glm", "auto") is False


async def test_user_message_only_models_cannot_run_tools(handler, monkeypatch):
    monkeypatch.setattr(handler, "_uses_user_message_only", lambda model: True)
    assert handler.supports_tools("o1-mini", "on") is False
    with pytest.raises(ToolsUnsupportedError):
        await handler.chat_completion_with_tools("o1-mini", MESSAGES, TOOLS)


async def test_base_handler_has_no_tools():
    class Plain(BaseAiHandler):
        def __init__(self):
            pass

        @property
        def deployment_id(self):
            return None

        async def chat_completion(self, *args, **kwargs):
            return "", "stop"

    assert Plain().supports_tools("m", "on") is False
    with pytest.raises(ToolsUnsupportedError):
        await Plain().chat_completion_with_tools("m", MESSAGES, TOOLS)
