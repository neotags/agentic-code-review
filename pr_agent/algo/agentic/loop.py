"""Bounded native tool-calling loop that gathers facts for the reviewer (it does not review)."""

import asyncio
import json
import time
from dataclasses import dataclass, field

from pr_agent.log import get_logger
from pr_agent.telemetry.llm_tracing import trace_span

BUDGET_REACHED_MESSAGE = "Budget reached. Write the notes now, from what you have gathered, without calling tools."


@dataclass
class Budget:
    max_iterations: int
    max_total_tokens: int
    deadline: float  # time.monotonic() value
    iterations: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add(self, usage: dict) -> None:
        self.iterations += 1
        self.prompt_tokens += usage.get("prompt_tokens") or 0
        self.completion_tokens += usage.get("completion_tokens") or 0

    def remaining_sec(self) -> float:
        return self.deadline - time.monotonic()

    def exhausted(self) -> bool:
        return (self.iterations >= self.max_iterations
                or self.prompt_tokens + self.completion_tokens >= self.max_total_tokens
                or self.remaining_sec() <= 0)


@dataclass
class ExploreResult:
    notes: str
    budget: Budget
    tool_calls: dict = field(default_factory=dict)


def _explored(content: str | None, tool_counts: dict) -> str:
    """Notes count only if at least one tool ran; otherwise they could only restate or guess from the diff."""
    if not tool_counts:
        get_logger().info("agentic_review: explorer answered without calling a tool; notes dropped")
        return ""
    return content or ""


def _tool_message(call: dict, content: str) -> dict:
    return {"role": "tool", "tool_call_id": call.get("id") or "", "content": content}


def _as_text(messages: list[dict]) -> list[dict]:
    """The history with tool calls and results as plain text, for the final turn, which sends no tools.

    Bedrock rejects a request whose history holds tool calls but which has no ``tools`` (litellm: "Bedrock doesn't
    support tool calling without `tools=` param specified"), and other providers may too.
    """
    names, flat = {}, []
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = call.get("function") or {}
                names[call.get("id") or ""] = function.get("name") or "?"
                calls.append(f"Called {function.get('name') or '?'}({function.get('arguments') or ''})")
            flat.append({"role": "assistant", "content": "\n".join(filter(None, [message.get("content"), *calls]))})
        elif message.get("role") == "tool":
            name = names.get(message.get("tool_call_id") or "", "the tool")
            flat.append({"role": "user", "content": f"Result of {name}:\n{message.get('content') or ''}"})
        else:
            flat.append(message)
    # Tool results, several per turn, then the budget message: merge runs of user messages, since Anthropic-family
    # APIs require user and assistant turns to alternate and not every proxy merges them.
    merged = []
    for message in flat:
        if merged and message.get("role") == "user" and merged[-1].get("role") == "user":
            text = f"{merged[-1].get('content') or ''}\n\n{message.get('content') or ''}"
            merged[-1] = {**merged[-1], "content": text}
        else:
            merged.append(message)
    return merged


async def explore(handler, model: str, system: str, user: str, registry, budget: Budget,
                  final_turn_reserve_sec: float = 20.0) -> ExploreResult:
    """Run the explorer until it answers without tool calls or the budget is spent, then force a final answer.

    Raises when a model call fails (including the final one); the caller turns that into an empty context.
    """
    with trace_span("agentic_review.explore", observation_type="agent", attributes={"gen_ai.request.model": model}) \
            as span:
        result = await _explore(handler, model, system, user, registry, budget, final_turn_reserve_sec)
        if span is not None:
            span.set_attribute("pr_agent.agentic.iterations", budget.iterations)
            span.set_attribute("pr_agent.agentic.tool_calls", sum(result.tool_calls.values()))
            span.set_attribute("gen_ai.usage.input_tokens", budget.prompt_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", budget.completion_tokens)
        return result


async def _dispatch(registry, call: dict, name: str) -> str:
    # The name comes from the model: only a registered tool's name may become a span name.
    name = name if name in (getattr(registry, "tools", None) or {}) else "unknown"
    with trace_span(f"tool {name}", observation_type="tool", attributes={"gen_ai.tool.name": name}):
        return await registry.dispatch(call)


async def _explore(handler, model: str, system: str, user: str, registry, budget: Budget,
                   final_turn_reserve_sec: float) -> ExploreResult:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    tool_counts: dict[str, int] = {}
    schemas = registry.schemas()
    while not budget.exhausted() and budget.remaining_sec() > final_turn_reserve_sec:
        timeout = budget.remaining_sec() - final_turn_reserve_sec
        response = await asyncio.wait_for(handler.chat_completion_with_tools(model, messages, schemas), timeout)
        budget.add(response.usage)
        messages.append(response.message)
        if not response.tool_calls:
            return ExploreResult(_explored(response.content, tool_counts), budget, tool_counts)
        for call in response.tool_calls:  # sequential: tools share one checkout and are cheap
            name = (call.get("function") or {}).get("name") or "?"
            tool_counts[name] = tool_counts.get(name, 0) + 1
            messages.append(_tool_message(call, await _dispatch(registry, call, name)))
    get_logger().info("agentic_review: explorer budget reached",
                      artifact={"iterations": budget.iterations, "tool_calls": json.dumps(tool_counts)})
    if not tool_counts:
        # Less time was left than the final-turn reserve, so no tool ran: a final call could only guess from the diff.
        return ExploreResult("", budget, tool_counts)
    final_messages = _as_text([*messages, {"role": "user", "content": BUDGET_REACHED_MESSAGE}])
    timeout = max(budget.remaining_sec(), 1.0)
    response = await asyncio.wait_for(handler.chat_completion_with_tools(model, final_messages, None), timeout)
    budget.add(response.usage)
    return ExploreResult(_explored(response.content, tool_counts), budget, tool_counts)
