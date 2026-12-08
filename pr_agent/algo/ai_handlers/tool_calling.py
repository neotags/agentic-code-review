"""Native tool-calling support shared by AI handlers (design/agentic_code_review.md, phase 1).

The classic ``chat_completion`` path is untouched; these helpers back the additive
``chat_completion_with_tools`` path used by the agentic review explorer.
"""

from dataclasses import dataclass, field

import httpx
import litellm
import openai

from pr_agent.algo.ai_handlers.litellm_helpers import EmptyTruncatedResponseError, _close_stream
from pr_agent.log import get_logger


class ToolsUnsupportedError(Exception):
    """The handler or model cannot run a native tool-calling request."""


@dataclass
class ToolCompletion:
    message: dict
    finish_reason: str | None
    usage: dict = field(default_factory=dict)

    @property
    def tool_calls(self) -> list[dict]:
        return self.message.get("tool_calls") or []

    @property
    def content(self) -> str:
        return self.message.get("content") or ""


def _field(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def assistant_message_dict(message) -> dict:
    """Normalize a LiteLLM assistant message to a plain dict that can be sent back as history."""
    result = {"role": "assistant", "content": _field(message, "content")}
    tool_calls = []
    for call in _field(message, "tool_calls") or []:
        function = _field(call, "function")
        tool_calls.append({
            "id": _field(call, "id"),
            "type": "function",
            "function": {"name": _field(function, "name"), "arguments": _field(function, "arguments") or ""},
        })
    if tool_calls:
        result["tool_calls"] = tool_calls
    return result


def usage_dict(response) -> dict:
    usage = _field(response, "usage")
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    elif not isinstance(usage, dict):
        usage = vars(usage)
    return {key: usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            if isinstance(usage.get(key), int)}


def _require_output(message: dict, finish_reason, model):
    content = message.get("content")
    if message.get("tool_calls") or (isinstance(content, str) and content.strip()):
        return
    error_cls = EmptyTruncatedResponseError if finish_reason == "length" else openai.APIError
    raise error_cls(
        f"Tool-calling response has neither content nor tool calls (finish_reason: {finish_reason})",
        request=httpx.Request("POST", model or ""), body=None)


def tool_completion_from_response(response, model=None):
    """Return ``(message, finish_reason, response)`` from a non-streaming tool-calling response."""
    if response is None or not _field(response, "choices"):
        raise openai.APIError(f"No choices in model response from {model}",
                              request=httpx.Request("POST", model or ""), body=None)
    choice = response["choices"][0]
    message = assistant_message_dict(choice["message"])
    finish_reason = choice["finish_reason"]
    _require_output(message, finish_reason, model)
    return message, finish_reason, response


async def handle_streaming_tool_response(response, model=None, stream_cleanup=None):
    """Collect a streamed tool-calling response, keeping ``delta.tool_calls`` (the classic collector drops them)."""
    try:
        chunks = [chunk async for chunk in response]
    except Exception as e:
        get_logger().error(f"Error handling streaming tool response: {e}")
        raise
    finally:
        if stream_cleanup is None:
            await _close_stream(response)
        else:
            stream_cleanup.append(response)
    built = litellm.stream_chunk_builder(chunks) if chunks else None
    return tool_completion_from_response(built, model)
