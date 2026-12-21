"""Optional Responses API transport for the existing OpenAI drivers."""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterator
from typing import Any

from ..infra.cost_mixin import prepare_strict_schema
from ..infra.rate_limits import LimitSnapshot, add_rate_limits, capture_rate_limits, limits_from_response
from ._effort import gpt_temperature_allowed, requested_effort
from ._usage_reporting import as_dict, text_value, usage_meta, value
from .base import _normalize_stop_reason, _tool_call_dict


def responses_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate Prompture's chat history, including tool results and images."""
    items: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role", "user")
        if role == "tool":
            content = message.get("content", "")
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message["tool_call_id"],
                    "output": content if isinstance(content, str) else json.dumps(content),
                }
            )
            continue
        if role == "assistant":
            items.extend(message.get("_openai_reasoning", []))
        content = message.get("content")
        if content is not None:
            if isinstance(content, list):
                blocks = []
                for original in content:
                    block = dict(original)
                    kind = block.get("type")
                    if kind == "text":
                        block["type"] = "output_text" if role == "assistant" else "input_text"
                        if role == "assistant":
                            block.setdefault("annotations", [])
                    elif kind == "audio" and block.get("source") is not None:
                        audio = block["source"]
                        if audio.source_type == "url":
                            raise ValueError("Audio input requires base64 data or a file_id")
                        block = {"type": "input_audio", "audio_url": f"data:{audio.media_type};base64,{audio.data}"}
                    elif kind == "image_url":
                        image = block["image_url"]
                        block = {
                            "type": "input_image",
                            "image_url": image["url"],
                            "detail": image.get("detail", "auto"),
                        }
                    blocks.append(block)
                content = blocks
            items.append({"role": role, "content": content})
        for call in message.get("tool_calls", []) or []:
            function = call["function"]
            arguments = function.get("arguments", "{}")
            items.append(
                {
                    "type": "function_call",
                    "call_id": call["id"],
                    "name": function["name"],
                    "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
                }
            )
    return items


def responses_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"type": "function", **tool["function"]}
        if tool.get("type") == "function" and "function" in tool
        else dict(tool)
        for tool in tools
    ]


def build_request(
    driver: Any,
    messages: list[dict[str, Any]],
    options: dict[str, Any],
    tools: list[dict[str, Any]] | None = None,
    *,
    counting: bool = False,
) -> dict[str, Any]:
    model = options.get("model", driver.model)
    request: dict[str, Any] = {"model": model, "input": responses_input(messages)}
    if model.startswith(("gpt-6.2-", "gpt-6.3-")) and request["input"] and request["input"][0].get("role") == "system":
        request["input"][0]["role"] = "developer"
    if tools:
        request["tools"] = responses_tools(tools)
        for tool in request["tools"]:
            if tool.get("type") == "video_read":
                tool.setdefault("execution", "server")
    if "text" in options:
        request["text"] = dict(options["text"])
    if options.get("json_mode"):
        schema = options.get("json_schema")
        request["text"] = {
            **request.get("text", {}),
            "format": {
                "type": "json_schema",
                "name": "extraction",
                "strict": True,
                "schema": prepare_strict_schema(schema),
            }
            if schema
            else {"type": "json_object"},
        }
    for key in ("instructions", "previous_response_id", "reasoning", "truncation"):
        if key in options:
            request[key] = options[key]
    effort = requested_effort(options)
    if effort and "reasoning" not in request:
        request["reasoning"] = {"effort": effort}
    reasoning = request.get("reasoning") or {}
    if model.startswith(("gpt-6.2-", "gpt-6.3-")):
        if reasoning.get("effort") not in (None, "low", "medium", "high", "xhigh", "max"):
            raise ValueError(f"Unsupported reasoning effort for {model}")
        if options.get("service_tier") == "flex":
            raise ValueError(f"{model} does not support Flex processing")
    if model.startswith("gpt-6.3-astra") and (
        options.get("service_tier") == "ultrafast" or reasoning.get("mode") == "pro"
    ):
        raise ValueError(f"{model} does not support Pro or Ultrafast mode")
    persistent = reasoning.get("experimental", {}).get("persistent")
    if persistent is not None:
        if model != "gpt-6.3-astra" or effort or reasoning.get("effort") or persistent.get("deadline") != "24h":
            raise ValueError("Persistent reasoning requires GPT-6.3 Astra, a 24h deadline and no fixed effort")
        if not any(t.get("type") == "clock" for t in request.get("tools", [])):
            raise ValueError("Persistent reasoning requires the hosted clock tool")
    if counting:
        return request
    request["max_output_tokens"] = options.get("max_output_tokens", options.get("max_tokens", 4096 if tools else 512))
    # Preserve the existing driver's stateless behavior. Callers can explicitly
    # enable storage when they want server-managed conversation state.
    request["store"] = options.get("store", False)
    for key in (
        "background",
        "background_options",
        "service_tier",
        "prompt_cache_key",
        "prompt_cache_retention",
        "prompt_cache_options",
        "parallel_tool_calls",
        "include",
        "timeout",
        "metadata",
    ):
        if key in options:
            request[key] = options[key]
    if (
        "temperature" in options
        and gpt_temperature_allowed(model, request)
        and driver._get_model_config("openai", model)["supports_temperature"]
    ):
        request["temperature"] = options["temperature"]
    if "tool_choice" in options:
        choice = options["tool_choice"]
        if isinstance(choice, dict) and "function" in choice:
            choice = {"type": "function", "name": choice["function"]["name"]}
        elif isinstance(choice, dict) and "name" in choice:
            choice = {"type": "function", **choice}
        request["tool_choice"] = choice
    if options.get("background_options") and not options.get("background"):
        raise ValueError("background_options requires background=True")
    if options.get("background_options", {}).get("completion_window") in {"2h", "8h"} and options.get(
        "service_tier", "default"
    ) not in {"default", "standard"}:
        raise ValueError("Discounted background completion windows require Standard processing")
    if options.get("background"):
        if options.get("store") is False:
            raise ValueError("Background responses require storage")
        request["store"] = True
    if not request["store"] and model.startswith(("gpt-6.2-", "gpt-6.3-")):
        request["include"] = list(dict.fromkeys([*request.get("include", []), "reasoning.encrypted_content"]))
    return request


def result_from_response(driver: Any, response: Any, model: str, options: dict[str, Any]) -> dict[str, Any]:
    status = text_value(response, "status")
    if status in ("queued", "in_progress"):
        return {
            "text": "",
            "tool_calls": [],
            "stop_reason": "pending",
            "meta": {
                "status": status,
                "response_id": value(response, "id"),
                "model_name": model,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost": 0.0,
                "raw_response": {},
            },
        }
    if status in ("failed", "cancelled"):
        from ..exceptions import DriverError

        raise DriverError(f"OpenAI Responses request {status}")
    reason = value(value(response, "incomplete_details"), "reason") if status == "incomplete" else "stop"
    raw_reason = "length" if reason == "max_output_tokens" else reason
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    reasoning_items = []
    for item in value(response, "output", []) or []:
        if value(item, "type") == "message":
            for part in value(item, "content", []) or []:
                if value(part, "type") == "output_text":
                    text_parts.append(value(part, "text", ""))
                elif value(part, "type") == "refusal":
                    text_parts.append(value(part, "refusal", ""))
        elif value(item, "type") == "reasoning" and text_value(item, "encrypted_content"):
            raw = as_dict(item)
            reasoning_items.append(
                {key: raw[key] for key in ("type", "id", "summary", "encrypted_content") if key in raw}
            )
        elif value(item, "type") == "function_call":
            tool_calls.append(
                _tool_call_dict(value(item, "call_id"), value(item, "name"), value(item, "arguments", "{}"), raw_reason)
            )
    meta = usage_meta(
        driver, "openai", model, value(response, "usage"), response=response, options=options, responses_api=True
    )
    meta["response_id"] = value(response, "id")
    meta["status"] = status
    meta["raw_response"] = as_dict(response)
    meta["raw_stop_reason"] = raw_reason
    return {
        **({"_openai_reasoning": reasoning_items} if reasoning_items else {}),
        "text": "".join(text_parts),
        "tool_calls": tool_calls,
        "meta": meta,
        "stop_reason": _normalize_stop_reason(raw_reason, tool_calls_present=bool(tool_calls)),
    }


_jobs_lock = threading.Lock()


def _remember_background(driver: Any, result: dict[str, Any], options: dict[str, Any]) -> bool:
    """Claim final usage once per response across concurrent polls on this driver.

    Retain only billing options and a completion flag for consistent repeat reads.
    Bound history so long-lived clients do not retain every completed response.
    """
    response_id = result["meta"].get("response_id")
    if not response_id:
        return False
    with _jobs_lock:
        jobs = vars(driver).setdefault("_background_jobs", OrderedDict())
        if response_id in jobs and jobs[response_id][0]:
            return False
        pending = result["stop_reason"] == "pending"
        jobs[response_id] = (
            not pending,
            {k: options[k] for k in ("background_options", "prompt_cache_retention", "service_tier") if k in options},
        )
        jobs.move_to_end(response_id)
        if len(jobs) > 4096:
            jobs.popitem(last=False)
        return not pending


def retrieved_result(
    driver: Any, response_id: str, response: Any, options: dict[str, Any], elapsed_ms: float
) -> dict[str, Any]:
    with _jobs_lock:
        saved = vars(driver).get("_background_jobs", {}).get(response_id, (False, {}))[1]
    effective = {**saved, **options}
    result = result_from_response(driver, response, value(response, "model") or driver.model, effective)
    if _remember_background(driver, result, effective):
        driver._fire_callback(
            "on_response",
            {"text": result["text"], "meta": result["meta"], "driver": type(driver).__name__, "elapsed_ms": elapsed_ms},
        )
        driver._auto_record_usage(result, elapsed_ms)
    return result


def generate(
    driver: Any, messages: list[dict[str, Any]], options: dict[str, Any], tools: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    request = build_request(driver, messages, options, tools)
    with capture_rate_limits() as limits:
        response = driver.client.responses.create(**request)
    result = result_from_response(driver, response, request["model"], options)
    if request.get("background"):
        _remember_background(driver, result, options)
    add_rate_limits(result["meta"], limits.snapshot)
    return result


async def agenerate(
    driver: Any, messages: list[dict[str, Any]], options: dict[str, Any], tools: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    request = build_request(driver, messages, options, tools)
    with capture_rate_limits() as limits:
        response = await driver.client.responses.create(**request)
    result = result_from_response(driver, response, request["model"], options)
    if request.get("background"):
        _remember_background(driver, result, options)
    add_rate_limits(result["meta"], limits.snapshot)
    return result


def _events(event: Any, state: dict[str, Any], live: bool) -> Iterator[Any]:
    from ..agents.live_events import TextDelta, ThinkingDelta, ToolInputDelta, ToolUseStart, ToolUseStop

    kind = value(event, "type")
    if kind == "response.output_text.delta":
        delta = value(event, "delta", "")
        state["text"] += delta
        yield TextDelta(delta) if live else {"type": "delta", "text": delta}
    elif kind == "response.reasoning_summary_text.delta":
        delta = value(event, "delta", "")
        yield ThinkingDelta(delta) if live else {"type": "thinking_delta", "text": delta}
    elif kind == "response.output_item.added":
        item = value(event, "item")
        if value(item, "type") == "function_call":
            state["tools"][value(item, "id")] = as_dict(item)
            if live:
                yield ToolUseStart(id=value(item, "call_id"), name=value(item, "name"))
    elif kind == "response.function_call_arguments.delta" and live:
        item = state["tools"].get(value(event, "item_id"))
        if item:
            yield ToolInputDelta(id=item["call_id"], fragment=value(event, "delta", ""))
    elif kind == "response.output_item.done" and live:
        item = value(event, "item")
        if value(item, "type") == "function_call":
            if value(item, "id") not in state["tools"]:
                yield ToolUseStart(id=value(item, "call_id"), name=value(item, "name"))
            call = _tool_call_dict(value(item, "call_id"), value(item, "name"), value(item, "arguments", "{}"), None)
            if call.get("arguments_error"):
                # The terminal event follows output_item.done. Wait for its
                # reason before deciding whether malformed JSON was truncated.
                state.setdefault("pending_tool_stops", []).append(call)
            else:
                yield ToolUseStop(id=call["id"], name=call["name"], input=call["arguments"])
    elif kind in ("response.completed", "response.incomplete", "response.failed"):
        state["response"] = value(event, "response")
    elif kind == "error":
        from ..exceptions import DriverError

        raise DriverError("OpenAI Responses stream returned an error")


def _pending_tool_stops(state: dict[str, Any]) -> Iterator[Any]:
    from ..agents.live_events import ToolUseStop

    response = state["response"]
    status = text_value(response, "status")
    if status == "incomplete":
        reason = text_value(value(response, "incomplete_details"), "reason")
    else:
        reason = "stop" if status == "completed" else "error"
    for call in state.get("pending_tool_stops", []):
        yield ToolUseStop(
            id=call["id"],
            name=call["name"],
            input=call["arguments"],
            truncated=reason == "max_output_tokens",
            raw_stop_reason=reason,
            arguments_error=call.get("arguments_error"),
        )


def _done(
    driver: Any,
    state: dict[str, Any],
    model: str,
    options: dict[str, Any],
    live: bool,
    limits: LimitSnapshot | None = None,
) -> Any:
    from ..agents.live_events import MessageStop

    if state["response"] is not None:
        result = result_from_response(driver, state["response"], model, options)
        add_rate_limits(result["meta"], limits)
        provider_state = {key: result[key] for key in ("_openai_reasoning",) if key in result}
        if live:
            return MessageStop(stop_reason=result["stop_reason"], usage=result["meta"], provider_state=provider_state)
        return {"type": "done", "text": result["text"], "meta": result["meta"], **provider_state}
    meta = usage_meta(driver, "openai", model, None, options=options, complete=False, responses_api=True)
    meta["raw_response"] = {}
    add_rate_limits(meta, limits)
    return (
        MessageStop(stop_reason="error", usage=meta) if live else {"type": "done", "text": state["text"], "meta": meta}
    )


def stream(
    driver: Any, messages: list[dict[str, Any]], options: dict[str, Any], tools: list[dict[str, Any]] | None = None
) -> Iterator[Any]:
    request = build_request(driver, messages, options, tools)
    if request.get("background_options", {}).get("completion_window") in ("2h", "8h"):
        raise ValueError("Discounted background completion windows do not support streaming")
    response_stream = driver.client.responses.create(**request, stream=True)
    state: dict[str, Any] = {"text": "", "tools": {}, "response": None}
    try:
        for event in response_stream:
            yield from _events(event, state, tools is not None)
        yield from _pending_tool_stops(state)
        limits = limits_from_response(getattr(response_stream, "response", None))
        yield _done(driver, state, request["model"], options, tools is not None, limits)
    finally:
        if callable(getattr(response_stream, "close", None)):
            response_stream.close()


async def astream(
    driver: Any, messages: list[dict[str, Any]], options: dict[str, Any], tools: list[dict[str, Any]] | None = None
) -> AsyncIterator[Any]:
    request = build_request(driver, messages, options, tools)
    if request.get("background_options", {}).get("completion_window") in ("2h", "8h"):
        raise ValueError("Discounted background completion windows do not support streaming")
    response_stream = await driver.client.responses.create(**request, stream=True)
    state: dict[str, Any] = {"text": "", "tools": {}, "response": None}
    try:
        async for event in response_stream:
            for output in _events(event, state, tools is not None):
                yield output
        for output in _pending_tool_stops(state):
            yield output
        limits = limits_from_response(getattr(response_stream, "response", None))
        yield _done(driver, state, request["model"], options, tools is not None, limits)
    finally:
        if callable(getattr(response_stream, "close", None)):
            await response_stream.close()
