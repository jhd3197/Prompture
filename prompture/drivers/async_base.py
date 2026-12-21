"""Async driver base class for LLM adapters."""

from __future__ import annotations

import hashlib
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

from ..infra.callbacks import DriverCallbacks
from .base import Driver

logger = logging.getLogger("prompture.async_driver")


class AsyncDriver(ABC):
    """Async adapter base. Implement ``async generate(prompt, options)``
    returning ``{"text": ..., "meta": {...}}``.

    The ``meta`` dict follows the same contract as :class:`Driver`:

    .. code-block:: python

        {
            "prompt_tokens": int,
            "completion_tokens": int,
            "total_tokens": int,
            "cost": float,
            "raw_response": dict,
        }
    """

    supports_json_mode: bool = False
    supports_json_schema: bool = False
    supports_messages: bool = False
    supports_tool_use: bool = False
    supports_streaming: bool = False
    supports_streaming_tool_use: bool = False
    supports_vision: bool = False
    #: The most tools one request may carry, or ``None`` for no known limit.
    #: Conversations defer tool schemas past it (see ``ToolLoader``) rather
    #: than send a request the provider would reject.
    max_tools: int | None = None

    callbacks: DriverCallbacks | None = None

    @abstractmethod
    async def generate(self, prompt: str, options: dict[str, Any]) -> dict[str, Any]: ...

    async def generate_messages(self, messages: list[dict[str, Any]], options: dict[str, Any]) -> dict[str, Any]:
        """Generate a response from a list of conversation messages (async).

        Default implementation flattens the messages into a single prompt
        and delegates to :meth:`generate`.  Drivers that natively support
        message arrays should override this and set
        ``supports_messages = True``.
        """
        prompt = Driver._flatten_messages(messages)
        return await self.generate(prompt, options)

    # ------------------------------------------------------------------
    # Tool use
    # ------------------------------------------------------------------

    async def generate_messages_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        options: dict[str, Any],
    ) -> dict[str, Any]:
        """Generate a response that may include tool calls (async).

        Returns a dict with keys: ``text``, ``meta``, ``tool_calls``, ``stop_reason``.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support tool use")

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    async def generate_messages_stream(
        self,
        messages: list[dict[str, Any]],
        options: dict[str, Any],
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield response chunks incrementally (async).

        Each chunk is a dict:
        - ``{"type": "delta", "text": str}``
        - ``{"type": "done", "text": str, "meta": dict}``
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support streaming")
        # yield is needed to make this an async generator
        yield  # pragma: no cover

    # ------------------------------------------------------------------
    # Live streaming with interleaved tool calls
    # ------------------------------------------------------------------

    async def generate_messages_with_tools_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        options: dict[str, Any],
    ) -> AsyncIterator[Any]:
        """Yield :class:`~prompture.agents.live_events.LiveEvent` for one
        assistant turn (async). Async sibling of
        :meth:`Driver.generate_messages_with_tools_stream`.

        Default: wraps the buffered async
        :meth:`generate_messages_with_tools` into a synthetic event sequence
        so every async driver supports the new path uniformly. Drivers that
        natively stream interleaved tool use should override this and set
        ``supports_streaming_tool_use = True``.
        """
        from ..agents.live_events import (
            MessageStop,
            TextDelta,
            ThinkingDelta,
            ToolInputDelta,
            ToolUseStart,
            ToolUseStop,
        )

        resp = await self.generate_messages_with_tools(messages, tools, options)
        text = resp.get("text", "") or ""
        reasoning = resp.get("reasoning_content")
        tool_calls = resp.get("tool_calls", []) or []
        stop_reason = resp.get("stop_reason", "end_turn") or "end_turn"
        meta = resp.get("meta", {}) or {}

        if reasoning:
            yield ThinkingDelta(text=reasoning)
        if text:
            yield TextDelta(text=text)

        import json as _json
        import uuid as _uuid

        for tc in tool_calls:
            tc_id = tc.get("id") or f"call_{_uuid.uuid4().hex[:24]}"
            tc_name = tc.get("name", "") or ""
            tc_args = tc.get("arguments", {}) or {}
            yield ToolUseStart(id=tc_id, name=tc_name)
            try:
                fragment = _json.dumps(tc_args)
            except (TypeError, ValueError):
                fragment = "{}"
            if fragment and fragment != "{}":
                yield ToolInputDelta(id=tc_id, fragment=fragment)
            yield ToolUseStop(
                id=tc_id,
                name=tc_name,
                input=tc_args,
                truncated=bool(tc.get("arguments_error")) and stop_reason in ("length", "max_tokens"),
                raw_stop_reason=meta.get("raw_stop_reason") if tc.get("arguments_error") else None,
                arguments_error=tc.get("arguments_error"),
            )

        provider_state = {"_google_parts": resp["_google_parts"]} if resp.get("_google_parts") is not None else {}
        yield MessageStop(stop_reason=stop_reason, usage=meta, provider_state=provider_state)

    # ------------------------------------------------------------------
    # Hook-aware wrappers
    # ------------------------------------------------------------------

    async def generate_with_hooks(self, prompt: str, options: dict[str, Any]) -> dict[str, Any]:
        """Wrap :meth:`generate` with on_request / on_response / on_error callbacks."""
        driver_name = getattr(self, "model", self.__class__.__name__)
        self._fire_callback(
            "on_request",
            {"prompt": prompt, "messages": None, "options": options, "driver": driver_name},
        )
        t0 = time.perf_counter()
        try:
            resp = await self.generate(prompt, options)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            self._fire_callback(
                "on_error",
                {"error": exc, "prompt": prompt, "messages": None, "options": options, "driver": driver_name},
            )
            self._auto_record_usage({}, elapsed_ms, status="error", error=exc)
            raise
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self._fire_callback(
            "on_response",
            {
                "text": resp.get("text", ""),
                "meta": resp.get("meta", {}),
                "driver": driver_name,
                "elapsed_ms": elapsed_ms,
            },
        )
        if resp.get("stop_reason") != "pending":
            self._auto_record_usage(resp, elapsed_ms)
        return resp

    async def generate_messages_with_hooks(
        self, messages: list[dict[str, Any]], options: dict[str, Any]
    ) -> dict[str, Any]:
        """Wrap :meth:`generate_messages` with callbacks."""
        driver_name = getattr(self, "model", self.__class__.__name__)
        self._fire_callback(
            "on_request",
            {"prompt": None, "messages": messages, "options": options, "driver": driver_name},
        )
        t0 = time.perf_counter()
        try:
            resp = await self.generate_messages(messages, options)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            self._fire_callback(
                "on_error",
                {"error": exc, "prompt": None, "messages": messages, "options": options, "driver": driver_name},
            )
            self._auto_record_usage({}, elapsed_ms, status="error", error=exc)
            raise
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self._fire_callback(
            "on_response",
            {
                "text": resp.get("text", ""),
                "meta": resp.get("meta", {}),
                "driver": driver_name,
                "elapsed_ms": elapsed_ms,
            },
        )
        if resp.get("stop_reason") != "pending":
            self._auto_record_usage(resp, elapsed_ms)
        return resp

    async def generate_messages_with_tools_with_hooks(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        options: dict[str, Any],
    ) -> dict[str, Any]:
        """Wrap :meth:`generate_messages_with_tools` with callbacks."""
        driver_name = getattr(self, "model", self.__class__.__name__)
        self._fire_callback(
            "on_request",
            {"prompt": None, "messages": messages, "options": options, "driver": driver_name},
        )
        t0 = time.perf_counter()
        try:
            resp = await self.generate_messages_with_tools(messages, tools, options)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            self._fire_callback(
                "on_error",
                {"error": exc, "prompt": None, "messages": messages, "options": options, "driver": driver_name},
            )
            self._auto_record_usage({}, elapsed_ms, status="error", error=exc)
            raise
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self._fire_callback(
            "on_response",
            {
                "text": resp.get("text", ""),
                "meta": resp.get("meta", {}),
                "driver": driver_name,
                "elapsed_ms": elapsed_ms,
            },
        )
        if resp.get("stop_reason") != "pending":
            self._auto_record_usage(resp, elapsed_ms)
        return resp

    # ------------------------------------------------------------------
    # Auto-recording to usage tracker
    # ------------------------------------------------------------------

    def _usage_model_name(self, model: str) -> str | None:
        """The ``provider/model`` string usage is recorded under, when the
        driver knows better than the class-name fallback. ``None`` keeps the
        default."""
        return None

    def _auto_record_usage(
        self,
        resp: dict[str, Any],
        elapsed_ms: float,
        *,
        status: str = "success",
        error: Exception | None = None,
    ) -> None:
        """Record a usage event to the global tracker.  Fire-and-forget."""
        try:
            from ..infra.ledger import _resolve_api_key_hash
            from ..infra.tracker import UsageEvent, _error_message, get_tracker, usage_metadata

            tracker = get_tracker()
            if not tracker._enabled:
                return

            meta = usage_metadata(resp.get("meta", {}) or {}) if resp else {}
            if status != "success":
                meta.setdefault("usage_complete", False)
                meta.setdefault("cost_status", "unknown")
            driver_name = (
                meta.get("model_name") or meta.get("returned_model") or getattr(self, "model", self.__class__.__name__)
            )

            # Drivers that know their own provider prefix qualify the name
            # themselves (e.g. OpenAI-compatible profiles).
            driver_name = self._usage_model_name(driver_name) or driver_name

            if "/" in driver_name:
                provider, model = driver_name.split("/", 1)
            else:
                # Class-name fallback. Strip the Async prefix first:
                # AsyncClaudeDriver is still the "claude" provider, and
                # "asyncclaude" vs "claude" would split one provider's
                # spend into two rows.
                cls_name = self.__class__.__name__.removeprefix("Async")
                provider = cls_name.removesuffix("Driver").lower()
                model = driver_name

            model_name = f"{provider}/{model}" if provider else model

            api_key = getattr(self, "api_key", None)
            api_key_hash = (
                hashlib.sha256(api_key.encode()).hexdigest()[:8]
                if isinstance(api_key, str) and api_key
                else _resolve_api_key_hash(model_name)
            )

            event = UsageEvent(
                model_name=model_name,
                provider=provider,
                api_key_hash=api_key_hash,
                prompt_tokens=meta.get("prompt_tokens", 0),
                completion_tokens=meta.get("completion_tokens", 0),
                total_tokens=meta.get("total_tokens", 0),
                cached_prompt_tokens=meta.get("cached_prompt_tokens", 0),
                cache_creation_tokens=meta.get("cache_creation_tokens", 0),
                cost=meta.get("cost", 0.0),
                elapsed_ms=elapsed_ms,
                status=status,
                error_type=type(error).__name__ if error else None,
                cache_hit=bool(meta.get("cache_hit", False)),
                metadata=meta,
                error_message=_error_message(error),
            )
            tracker.record(event)
        except Exception:
            pass  # fire-and-forget

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fire_callback(self, event: str, payload: dict[str, Any]) -> None:
        """Invoke a single callback, swallowing and logging any exception."""
        if self.callbacks is None:
            return
        cb = getattr(self.callbacks, event, None)
        if cb is None:
            return
        try:
            cb(payload)
        except Exception:
            logger.exception("Callback %s raised an exception", event)

    def _should_use_json_schema(self, provider: str, model: str) -> bool:
        """Check whether *model* supports structured output (``json_schema``).

        Uses models.dev capability metadata.  Returns ``True`` (optimistic)
        when the model is unknown so that we try the richer mode first.
        """
        from ..infra.model_rates import get_model_capabilities

        caps = get_model_capabilities(provider, model)
        if caps is None:
            return True  # unknown model — optimistically try
        return caps.supports_structured_output is not False

    @staticmethod
    def _inject_schema_into_messages(
        messages: list[dict[str, Any]], json_schema: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Append schema instructions to the last user message.

        Used when falling back from ``json_schema`` mode to plain
        ``json_object`` mode so the model still knows the target structure.
        """
        import json as _json

        messages = [dict(m) for m in messages]  # shallow copy
        schema_str = _json.dumps(json_schema, indent=2)
        note = (
            "\n\nReturn a JSON object that validates against this schema:\n"
            f"{schema_str}\n"
            "If a value is unknown use null."
        )
        for msg in reversed(messages):
            if msg["role"] == "user":
                if isinstance(msg["content"], str):
                    msg["content"] += note
                break
        return messages

    def _validate_model_capabilities(
        self,
        provider: str,
        model: str,
        *,
        using_tool_use: bool = False,
        using_json_schema: bool = False,
        using_vision: bool = False,
    ) -> None:
        """Log warnings when the model may not support a requested feature.

        Uses models.dev metadata as a secondary signal.  Warnings only — the
        API is the final authority and models.dev data may be stale.
        """
        from ..infra.model_rates import get_model_capabilities

        caps = get_model_capabilities(provider, model)
        if caps is None:
            return

        if using_tool_use and caps.supports_tool_use is False:
            logger.warning(
                "Model %s/%s may not support tool use according to models.dev metadata",
                provider,
                model,
            )
        if using_json_schema and caps.supports_structured_output is False:
            logger.warning(
                "Model %s/%s may not support structured output / JSON schema according to models.dev metadata",
                provider,
                model,
            )
        if using_vision and caps.supports_vision is False:
            logger.warning(
                "Model %s/%s may not support vision/image inputs according to models.dev metadata",
                provider,
                model,
            )

    def _check_vision_support(self, messages: list[dict[str, Any]]) -> None:
        """Raise if messages contain image blocks and the driver lacks vision support."""
        if self.supports_vision:
            return
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "image":
                        raise NotImplementedError(
                            f"{self.__class__.__name__} does not support vision/image inputs. "
                            "Use a vision-capable model."
                        )

    def _prepare_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Transform universal message format into provider-specific wire format.

        Vision-capable async drivers override this to convert the universal
        image blocks into their provider-specific format.
        """
        self._check_vision_support(messages)
        return messages

    # Re-export the static helper for convenience
    _flatten_messages = staticmethod(Driver._flatten_messages)
