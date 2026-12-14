"""Keep tool schemas and tool results from flooding the context window.

Three loop-level helpers shared by :class:`Conversation` and
:class:`AsyncConversation`:

* :func:`shape_tool_results` — results that are too large, alone or as a
  parallel batch, are moved into an :class:`ArtifactStore` and replaced by a
  head/tail preview plus a handle.  The model reads them back with the
  ``read_tool_result`` tool instead of losing everything past a cut-off.
* :class:`ToolLoader` — when the tool schemas themselves are too large, or
  there are more tools than the model accepts in one request (the driver's
  ``max_tools``), only a ``search_tools`` / ``load_tools`` pair is sent, plus
  the tools most relevant to the message when ``seed_tools`` is set.  The
  schemas the model loads stay loaded, up to that per-request limit.
* :func:`repair_tool_pairs` — every assistant tool call gets a result and no
  result is left without its call, so an interrupted run does not leave a
  history that providers reject.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ..execution.context import ArtifactStore, ToolCatalog, count_tokens
from .tools_schema import ToolDefinition, ToolRegistry, tool_from_function

logger = logging.getLogger("prompture.agents.tool_context")

__all__ = [
    "LOAD_TOOLS_NAME",
    "READ_TOOL_RESULT_NAME",
    "SEARCH_TOOLS_NAME",
    "ToolContextMixin",
    "ToolLoader",
    "ToolResultPolicy",
    "make_read_tool_result",
    "repair_tool_pairs",
    "shape_tool_results",
]

READ_TOOL_RESULT_NAME = "read_tool_result"
SEARCH_TOOLS_NAME = "search_tools"
LOAD_TOOLS_NAME = "load_tools"

INTERRUPTED_TOOL_RESULT = (
    "Error: this tool call was not executed because the run was interrupted. Call it again if you still need it."
)


# ---------------------------------------------------------------------------
# Large tool results
# ---------------------------------------------------------------------------


@dataclass
class ToolResultPolicy:
    """When a tool result stays inline and when it is moved out of context.

    Attributes:
        per_call_tokens: A single result above this is offloaded.
        batch_tokens: When one round's results together exceed this, the
            largest are offloaded first until the round fits.
        max_chars: Optional hard character ceiling per result (the legacy
            ``max_tool_result_length``); exceeding it also offloads.
        preview_chars: Characters kept from each end of an offloaded result.
        offload: ``False`` restores plain head truncation with no handle.
        error_chars: Error results are never offloaded, only cut to this.
    """

    per_call_tokens: int = 4000
    batch_tokens: int = 12000
    max_chars: int | None = None
    preview_chars: int = 300
    offload: bool = True
    error_chars: int = 2000

    def __post_init__(self) -> None:
        if self.per_call_tokens > self.batch_tokens:
            raise ValueError(f"per_call_tokens ({self.per_call_tokens}) must be <= batch_tokens ({self.batch_tokens})")

    @property
    def truncate_chars(self) -> int:
        """Inline length used when offloading is off."""
        return self.max_chars if self.max_chars is not None else self.per_call_tokens * 4


def _preview(text: str, chars: int) -> str:
    if len(text) <= chars * 2:
        return text
    return f"{text[:chars]}\n...\n{text[-chars:]}"


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n\n[... result truncated ({len(text):,} chars total)]"


def shape_tool_results(
    batch: Sequence[tuple[str, str, bool]],
    *,
    policy: ToolResultPolicy,
    store: ArtifactStore,
    scope: str,
) -> tuple[list[str], int]:
    """Decide what each result in one round of tool calls looks like in history.

    Args:
        batch: ``(tool_name, result_text, is_error)`` for every call in the round.
        policy: Thresholds.
        store: Where offloaded results go.
        scope: Artifact scope; only this conversation can read them back.

    Returns:
        ``(contents, offloaded_count)`` with ``contents`` in batch order.
    """
    contents = [text for _name, text, _err in batch]
    over_chars = [policy.max_chars is not None and len(text) > policy.max_chars for text in contents]
    # Tokens never outnumber characters, so a short round skips the tokenizer entirely.
    if sum(len(text) for text in contents) < policy.per_call_tokens and not any(over_chars):
        return contents, 0
    tokens = [count_tokens(text) for text in contents]
    total = sum(tokens)

    blocked: set[int] = set()
    for i, (_name, _text, is_error) in enumerate(batch):
        if is_error:
            if len(contents[i]) > policy.error_chars:
                contents[i] = _truncate(contents[i], policy.error_chars)
                shortened = count_tokens(contents[i])
                total -= tokens[i] - shortened
                tokens[i] = shortened
            continue
        if tokens[i] > policy.per_call_tokens or over_chars[i]:
            blocked.add(i)

    remaining = total - sum(tokens[i] for i in blocked)
    for i in sorted(range(len(batch)), key=lambda j: -tokens[j]):
        if remaining <= policy.batch_tokens:
            break
        if i in blocked or batch[i][2]:
            continue
        blocked.add(i)
        remaining -= tokens[i]

    # A tight char ceiling also bounds the preview, so the stub stays well under the limit.
    preview_chars = min(policy.preview_chars, policy.truncate_chars // 4)
    offloaded = 0
    for i in sorted(blocked):
        name, text, _err = batch[i]
        if not policy.offload:
            contents[i] = _truncate(text, policy.truncate_chars)
            continue
        ref = store.put(text, scope=scope, kind="tool_result", source=name)
        offloaded += 1
        contents[i] = (
            f"[Result of {name} was too large to keep in context: {ref.size_chars:,} chars "
            f"(~{ref.approx_tokens:,} tokens). It is stored as {ref.handle}]\n"
            f"Read what you need with {READ_TOOL_RESULT_NAME}(handle, query=...) for matching sections "
            f"or offset=... for a page, or call {name} again with narrower arguments.\n\n"
            f"Preview (first and last {preview_chars} chars):\n{_preview(text, preview_chars)}"
        )
        logger.debug("Offloaded %s result (%d chars) to %s", name, ref.size_chars, ref.handle)
    return contents, offloaded


def make_read_tool_result(store: ArtifactStore, scope: str, *, page_chars: int = 8000) -> ToolDefinition:
    """The tool the model uses to read an offloaded result back."""

    def read_tool_result(handle: str, query: str = "", offset: int = 0, max_chars: int = 4000) -> str:
        """Read part of a tool result that was too large to keep in context.

        Args:
            handle: The artifact:// handle given in place of the result.
            query: Keywords; returns the sections around the best matches.
            offset: Character offset to read from when no query is given.
            max_chars: How much to return (capped).
        """
        limit = max(200, min(int(max_chars), page_chars))
        try:
            if query:
                return store.excerpt(handle, scope=scope, query=query, max_chars=limit)
            text = store.text(handle, scope=scope)
        except KeyError:
            return f"Error: no stored result {handle!r}. Stored results do not survive a reload; call the tool again."
        except PermissionError as exc:
            return f"Error: {exc}"
        start = max(0, int(offset))
        end = min(len(text), start + limit)
        footer = f"\n[chars {start:,}-{end:,} of {len(text):,}"
        footer += f"; next offset={end}]" if end < len(text) else "; end of result]"
        return text[start:end] + footer

    return tool_from_function(read_tool_result)


# ---------------------------------------------------------------------------
# Deferred tool loading
# ---------------------------------------------------------------------------


_WORDS = re.compile(r"[a-z0-9]+")
# Words that say nothing about which tool a request needs. Plain overlap
# counts them, which let a tool whose description says "the" and "in" outrank
# get_weather for "What's the weather in Lima?".
_STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "get",
        "give",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "please",
        "s",
        "show",
        "tell",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "this",
        "to",
        "us",
        "use",
        "using",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)


def _rank_terms(text: str) -> set[str]:
    out = set()
    for word in _WORDS.findall((text or "").casefold()):
        if word in _STOP_WORDS or len(word) < 2:
            continue
        out.add(word[:-1] if len(word) > 3 and word.endswith("s") else word)
    return out


def rank_tool(query: str, summary: Any) -> float:
    """How well a tool fits *query*: its name's words count three times its description's.

    The ranking ``search_tools`` and seeding use. Stop words are ignored and a
    trailing plural ``s`` is folded, so "invoices" finds ``get_invoice``.
    """
    wanted = _rank_terms(query)
    if not wanted:
        return 0.0
    name_hits = len(wanted & _rank_terms(str(summary.name).replace("_", " ")))
    description_hits = len(wanted & _rank_terms(summary.description or ""))
    return (3 * name_hits + description_hits) / (4 * len(wanted))


class ToolLoader:
    """Sends tool schemas on demand once a registry is too large to send whole.

    Args:
        defer: ``True`` always defers, ``False`` never does, ``"auto"`` defers
            once the full schemas would cost more than ``auto_threshold_tokens``.
        auto_threshold_tokens: Schema size that switches ``"auto"`` on.
        preload: Tools whose schemas are always sent, deferred or not.
        seed: When deferring, load the schemas of this many tools most
            relevant to each new user message before the model's first step,
            so the likely tools are already in hand instead of behind a search.
            ``0`` (default) loads nothing up front.
        max_tools: The most tools one request may carry, usually the driver's
            :attr:`~prompture.drivers.base.Driver.max_tools`. A registry over it
            is deferred even when ``defer`` is ``False``, because sending it
            whole would be rejected, and the tools sent never exceed it: the
            least recently used loaded tools go back to being searchable.
    """

    def __init__(
        self,
        *,
        defer: bool | Literal["auto"] = "auto",
        auto_threshold_tokens: int = 8000,
        preload: Iterable[str] = (),
        seed: int = 0,
        max_tools: int | None = None,
    ) -> None:
        self.defer = defer
        self.auto_threshold_tokens = auto_threshold_tokens
        self.seed = max(0, int(seed))
        self.max_tools = max_tools
        self.pinned: frozenset[str] = frozenset(preload)
        self.loaded: set[str] = set(self.pinned)
        # Recency of each loaded tool, for choosing what to unload at the cap.
        self._last_touched: dict[str, int] = {}
        self._clock = 0
        self._seed_key: str | None = None
        self._warned_limit = False
        self._size_cache: tuple[tuple[str, ...], int] | None = None

    def schema_tokens(self, registry: ToolRegistry) -> int:
        key = tuple(registry.names)
        if self._size_cache is None or self._size_cache[0] != key:
            self._size_cache = (key, count_tokens(json.dumps(registry.to_openai_format())))
        return self._size_cache[1]

    def over_limit(self, registry: ToolRegistry, reserve: int = 0) -> bool:
        """Whether sending every tool, plus ``reserve`` helpers, would pass ``max_tools``."""
        return bool(self.max_tools) and len(registry) + reserve > self.max_tools  # type: ignore[operator]

    def is_deferring(self, registry: ToolRegistry, reserve: int = 0) -> bool:
        if not registry:
            return False
        if self.over_limit(registry, reserve):
            if self.defer is False and not self._warned_limit:
                logger.warning(
                    "%d tools is over this model's limit of %d per request; deferring tool schemas "
                    "although defer_tools=False, since the request would be rejected otherwise",
                    len(registry),
                    self.max_tools,
                )
                self._warned_limit = True
            return True
        if self.defer is False:
            return False
        if self.defer is True:
            return True
        return self.schema_tokens(registry) > self.auto_threshold_tokens

    def touch(self, name: str) -> None:
        """Load *name* (or mark it used), making it the most recent."""
        self._clock += 1
        self.loaded.add(name)
        self._last_touched[name] = self._clock

    def mark_used(self, name: str, registry: ToolRegistry) -> None:
        """A tool called by name without loading it is loaded from then on."""
        if name in registry:
            self.touch(name)

    def seed_from(self, query: str | None, registry: ToolRegistry) -> list[str]:
        """Load the ``seed`` tools most relevant to *query*, once per new query."""
        if not self.seed or not query or query == self._seed_key:
            return []
        self._seed_key = query
        hits = ToolCatalog(registry).search(query, limit=self.seed, min_relevance=0.01, rank=rank_tool)
        for summary in hits:
            self.touch(summary.name)
        return [s.name for s in hits]

    def visible(self, registry: ToolRegistry, *, reserve: int = 0, deferring: bool | None = None) -> ToolRegistry:
        """The user tools whose schemas go to the model this round.

        ``reserve`` is the number of helper tools sent beside them, counted
        against ``max_tools``.
        """
        if deferring is None:
            deferring = self.is_deferring(registry)
        if not deferring:
            return registry
        names = [n for n in registry.names if n in self.loaded]
        cap = None if not self.max_tools else max(0, self.max_tools - reserve)
        if cap is not None and len(names) > cap:
            # Preloaded tools stay; the rest by how recently they were loaded or used.
            pinned = [n for n in names if n in self.pinned][:cap]
            others = sorted(
                (n for n in names if n not in self.pinned),
                key=lambda n: self._last_touched.get(n, 0),
                reverse=True,
            )
            keep = set(pinned) | set(others[: cap - len(pinned)])
            for name in names:
                if name not in keep:
                    self.loaded.discard(name)
            names = [n for n in names if n in keep]
        return registry.subset(names)

    def meta_tools(self, registry_getter: Callable[[], ToolRegistry]) -> list[ToolDefinition]:
        registry = registry_getter()
        deferred = [n for n in registry.names if n not in self.loaded]
        listing = ", ".join(deferred)
        if len(listing) > 1500:
            listing = listing[:1500].rsplit(", ", 1)[0] + f", ... ({len(deferred)} total)"

        def search_tools(query: str, limit: int = 8) -> str:
            reg = registry_getter()
            catalog = ToolCatalog(reg)
            hits = catalog.search(query, limit=max(1, int(limit)), min_relevance=0.01, rank=rank_tool)
            if not hits:
                needle = query.casefold().strip()
                hits = [s for s in catalog.summaries() if needle and needle in s.name.casefold()][: int(limit)]
            if not hits:
                return f"No tools matched {query!r}. Try other keywords."
            lines = [
                f"- {s.name}{' (loaded)' if s.name in self.loaded else ''}: {s.description or '(no description)'}"
                for s in hits
            ]
            return "\n".join(lines) + f"\n\nCall {LOAD_TOOLS_NAME} with the names you need."

        def load_tools(names: list[str]) -> str:
            reg = registry_getter()
            found = [n for n in names if n in reg]
            missing = [n for n in names if n not in reg]
            for name in found:
                self.touch(name)
            parts = []
            if found:
                parts.append(f"Loaded {', '.join(found)}. Their full schemas are available from your next step on.")
                parts.extend(reg.get(n).to_prompt_format() for n in found)  # type: ignore[union-attr]
            if missing:
                parts.append(f"Unknown tools: {', '.join(missing)}. Use {SEARCH_TOOLS_NAME} to find exact names.")
            return "\n\n".join(parts)

        return [
            tool_from_function(
                search_tools,
                description=(
                    f"Search tools that are available but whose schemas are not loaded yet. "
                    f"Deferred tools: {listing}. Returns names and one-line descriptions. "
                    f"When the task needs a capability your loaded tools lack, check here "
                    f"before saying it can't be done."
                ),
                max_description_chars=None,
            ),
            tool_from_function(
                load_tools,
                description=(
                    "Load the full schemas of the named tools so you can call them. "
                    "Until a deferred tool is loaded you know only its name, not its "
                    "parameters, so load it before the first call instead of guessing "
                    "arguments. Load several in one call when you need them together. "
                    "Loaded tools stay available for the rest of the conversation."
                ),
            ),
        ]


# ---------------------------------------------------------------------------
# Conversation wiring
# ---------------------------------------------------------------------------


def history_state(response: dict[str, Any]) -> dict[str, Any]:
    """Opaque provider items that accompany the normalized assistant message."""
    return {key: response[key] for key in ("_google_parts", "_openai_reasoning") if response.get(key) is not None}


class ToolContextMixin:
    """The tool-context state and helpers shared by the sync and async conversations."""

    _tools: ToolRegistry
    _system_prompt: str | None
    _conversation_id: str

    def _init_tool_context(
        self,
        *,
        max_tool_result_length: int | None,
        tool_result_policy: ToolResultPolicy | None,
        defer_tools: bool | Literal["auto"],
        preload_tools: Iterable[str] | None,
        seed_tools: int = 0,
    ) -> None:
        # An explicit max_tool_result_length=None keeps the old "never shorten" meaning.
        if tool_result_policy is None and max_tool_result_length is not None:
            tool_result_policy = ToolResultPolicy(max_chars=max_tool_result_length)
        self._tool_result_policy = tool_result_policy
        self._artifacts = ArtifactStore()
        self._has_offloaded = False
        self._tool_loader = ToolLoader(defer=defer_tools, preload=preload_tools or (), seed=seed_tools)
        self._system_tools = ToolRegistry()

    def _reset_tool_context(self) -> None:
        self._artifacts.clear()
        self._has_offloaded = False

    def _active_tools(self) -> ToolRegistry:
        """Tools whose schemas the model sees this round.

        User tools, minus the ones still deferred, plus the built-in helpers
        this conversation currently needs (tool search/load while deferring,
        ``read_tool_result`` once something was offloaded).  A user tool with
        the same name always wins over a helper.
        """
        loader = self._tool_loader
        # The model's own cap on tools per request (OpenAI: 128); None when unlimited.
        loader.max_tools = getattr(getattr(self, "_driver", None), "max_tools", None)
        system = ToolRegistry()
        helpers = []
        deferring = loader.is_deferring(self._tools, reserve=1 if self._has_offloaded else 0)
        if deferring:
            loader.seed_from(self._latest_user_text(), self._tools)
            helpers.extend(loader.meta_tools(lambda: self._tools))
        if self._has_offloaded:
            helpers.append(make_read_tool_result(self._artifacts, self._conversation_id))
        for td in helpers:
            if td.name not in self._tools:
                system.add(td)
        self._system_tools = system
        visible = loader.visible(self._tools, reserve=len(system), deferring=deferring)
        if not system:
            return visible
        active = ToolRegistry()
        for td in [*visible.definitions, *system.definitions]:
            active.add(td)
        return active

    def _latest_user_text(self) -> str:
        """The text of the newest user message, the query tool seeding ranks against."""
        for message in reversed(getattr(self, "_messages", []) or []):
            if message.get("role") != "user":
                continue
            content = message.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            return ""
        return ""

    def _dispatch_registry(self, name: str) -> ToolRegistry:
        """Registry that executes *name*: a helper or the user's tools."""
        if name in self._system_tools and name not in self._tools:
            return self._system_tools
        self._tool_loader.mark_used(name, self._tools)
        return self._tools

    def _all_callable_tools(self) -> ToolRegistry:
        """User tools plus active helpers, for parsing simulated tool calls."""
        if not self._system_tools:
            return self._tools
        merged = ToolRegistry()
        for td in [*self._tools.definitions, *self._system_tools.definitions]:
            merged.add(td)
        return merged

    def _shape_tool_results(self, batch: list[tuple[str, str, bool]]) -> list[str]:
        """History content for one round of results (see :func:`shape_tool_results`)."""
        if self._tool_result_policy is None:
            return [text for _name, text, _err in batch]
        contents, offloaded = shape_tool_results(
            batch,
            policy=self._tool_result_policy,
            store=self._artifacts,
            scope=self._conversation_id,
        )
        if offloaded:
            self._has_offloaded = True
        return contents

    def _simulated_system_prompt(self) -> str:
        """System prompt plus the prompt-format description of this round's tools."""
        from .simulated_tools import build_tool_prompt

        tool_prompt = build_tool_prompt(self._active_tools())
        return f"{self._system_prompt}\n\n{tool_prompt}" if self._system_prompt else tool_prompt


# ---------------------------------------------------------------------------
# Tool call / result pairing
# ---------------------------------------------------------------------------


def _call_ids(message: dict[str, Any]) -> list[str]:
    ids = []
    for call in message.get("tool_calls") or ():
        identifier = call.get("id") if isinstance(call, dict) else getattr(call, "id", None)
        if identifier:
            ids.append(str(identifier))
    return ids


def repair_tool_pairs(messages: list[dict[str, Any]]) -> int:
    """Make every tool call have exactly one result, in place.

    A call with no result (the run stopped between the call and its execution)
    gets a synthetic error result right after the results that do exist.  A
    ``tool`` message that does not answer a call in the assistant message
    before it is dropped.  Providers reject both shapes outright.

    Returns:
        How many messages were inserted or dropped.
    """
    changes = 0
    out: list[dict[str, Any]] = []
    i = 0
    n = len(messages)
    while i < n:
        message = messages[i]
        i += 1
        role = message.get("role")
        if role == "tool":
            changes += 1
            continue
        out.append(message)
        if role != "assistant" or not message.get("tool_calls"):
            continue
        ids = _call_ids(message)
        answered: set[str] = set()
        while i < n and messages[i].get("role") == "tool":
            result = messages[i]
            i += 1
            call_id = str(result.get("tool_call_id") or "")
            if call_id in ids and call_id not in answered:
                out.append(result)
                answered.add(call_id)
            else:
                changes += 1
        for call_id in ids:
            if call_id not in answered:
                out.append({"role": "tool", "tool_call_id": call_id, "content": INTERRUPTED_TOOL_RESULT})
                changes += 1
    if changes:
        logger.info("Repaired %d unpaired tool call/result message(s) in history", changes)
        messages[:] = out
    return changes
