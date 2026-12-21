"""Live model rates from models.dev API with local caching.

Fetches pricing and metadata for LLM models from https://models.dev/api.json,
caches locally with TTL-based auto-refresh, and provides lookup functions
used by drivers for cost calculations.
"""

import contextlib
import json
import logging
import threading
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# Maps prompture provider names to models.dev provider names.
# Derived from ProviderDescriptor.models_dev_name so there is a single source of truth.
def _build_provider_map() -> dict[str, str]:
    from ..drivers.provider_descriptors import PROVIDER_DESCRIPTOR_MAP

    return {
        name: desc.models_dev_name
        for name, desc in PROVIDER_DESCRIPTOR_MAP.items()
        if desc.models_dev_name and not desc.alias_for
    }


PROVIDER_MAP: dict[str, str] = _build_provider_map()

# Proxy providers that re-expose models from other providers.  Used by
# _lookup_model() to trigger a cross-provider search when the proxy's own
# name isn't present in models.dev.
_PROXY_PROVIDERS: frozenset[str] = frozenset({"cachibot"})

_API_URL = "https://models.dev/api.json"
_CACHE_DIR = Path.home() / ".prompture" / "cache"
_CACHE_FILE = _CACHE_DIR / "models_dev.json"
_META_FILE = _CACHE_DIR / "models_dev_meta.json"

_lock = threading.Lock()
_data: dict[str, Any] | None = None
_loaded = False

# Lifecycle cache: maps models.dev provider name → {model_id: lifecycle_dict}
_lifecycle_cache: dict[str, dict[str, dict[str, Any]]] = {}
_lifecycle_lock = threading.Lock()


def _get_ttl_days() -> int:
    """Get TTL from settings if available, otherwise default to 7."""
    try:
        from .settings import settings

        return getattr(settings, "model_rates_ttl_days", 7)
    except Exception:
        return 7


def _cache_is_valid() -> bool:
    """Check whether the local cache exists and is within TTL."""
    if not _CACHE_FILE.exists() or not _META_FILE.exists():
        return False
    try:
        meta = json.loads(_META_FILE.read_text(encoding="utf-8"))
        fetched_at = datetime.fromisoformat(meta["fetched_at"])
        ttl_days = meta.get("ttl_days", _get_ttl_days())
        age = datetime.now(timezone.utc) - fetched_at
        return bool(age.total_seconds() < ttl_days * 86400)
    except Exception:
        return False


def _write_cache(data: dict[str, Any]) -> None:
    """Write API data and metadata to local cache."""
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _CACHE_FILE.write_text(json.dumps(data), encoding="utf-8")
        meta = {
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "ttl_days": _get_ttl_days(),
        }
        _META_FILE.write_text(json.dumps(meta), encoding="utf-8")
    except Exception as exc:
        logger.debug("Failed to write model rates cache: %s", exc)


def _read_cache() -> dict[str, Any] | None:
    """Read cached API data from disk."""
    try:
        return json.loads(_CACHE_FILE.read_text(encoding="utf-8"))  # type: ignore[no-any-return]
    except Exception:
        return None


def _fetch_from_api() -> dict[str, Any] | None:
    """Fetch fresh data from models.dev API."""
    try:
        import requests

        resp = requests.get(_API_URL, timeout=15)
        resp.raise_for_status()
        return resp.json()  # type: ignore[no-any-return]
    except Exception as exc:
        logger.debug("Failed to fetch model rates from %s: %s", _API_URL, exc)
        return None


def _ensure_loaded() -> dict[str, Any] | None:
    """Lazy-load data: use cache if valid, otherwise fetch from API."""
    global _data, _loaded
    if _loaded:
        return _data

    with _lock:
        # Double-check after acquiring lock
        if _loaded:
            return _data

        if _cache_is_valid():
            _data = _read_cache()
            if _data is not None:
                _loaded = True
                return _data

        # Cache missing or expired — fetch fresh
        fresh = _fetch_from_api()
        if fresh is not None:
            _data = fresh
            _write_cache(fresh)
        else:
            # Fetch failed — try stale cache as last resort
            _data = _read_cache()

        _loaded = True
        return _data


def _strip_to_base_model(model_id: str) -> str | None:
    """Try to derive the base model name from a versioned or fine-tuned model ID.

    Handles common patterns:
    - Date-versioned: ``gpt-4o-2024-08-06`` → ``gpt-4o``
    - Fine-tuned: ``ft:gpt-4o-mini:org:name:id`` → ``gpt-4o-mini``
    - Snapshot suffixes: ``claude-3-opus-20240229`` → ``claude-3-opus``

    Returns ``None`` if no base model can be derived or if the result
    would be identical to the input.
    """
    import re

    candidate: str | None = None

    # Fine-tuned models: ft:base-model:rest
    if model_id.startswith("ft:"):
        parts = model_id.split(":", 2)
        if len(parts) >= 2 and parts[1]:
            candidate = parts[1]

    # Date-versioned: strip trailing -YYYY-MM-DD or -YYYYMMDD
    if candidate is None:
        stripped = re.sub(r"-\d{4}-?\d{2}-?\d{2}$", "", model_id)
        if stripped != model_id:
            candidate = stripped

    return candidate if candidate and candidate != model_id else None


def _lookup_in_provider(
    data: dict[str, Any],
    api_provider: str,
    model_id: str,
) -> dict[str, Any] | None:
    """Lookup a model in a specific provider's data, with base-model fallback."""
    provider_data = data.get(api_provider)
    if not isinstance(provider_data, dict):
        return None

    models = provider_data.get("models", provider_data)
    if not isinstance(models, dict):
        return None

    # Exact match first
    entry = models.get(model_id)
    if entry is not None:
        return dict(entry)

    # Fallback: try base model name (date-stripped / fine-tune prefix)
    base = _strip_to_base_model(model_id)
    if base is not None:
        hit = models.get(base)
        return dict(hit) if hit is not None else None

    return None


def _lookup_model(provider: str, model_id: str) -> dict[str, Any] | None:
    """Find a model entry in the cached data.

    The API structure is ``{provider: {model_id: {...}, ...}, ...}``.

    When an exact match isn't found, attempts to match by stripping date
    suffixes or fine-tune prefixes (e.g. ``gpt-4o-2024-08-06`` → ``gpt-4o``).

    For proxy providers (e.g. ``cachibot``), the model_id may contain the
    real upstream provider (e.g. ``openai/gpt-4o``).  In that case, the
    lookup is redirected to the upstream provider in models.dev.
    """
    data = _ensure_loaded()
    if data is None:
        return None

    api_provider = PROVIDER_MAP.get(provider, provider)

    # Try direct lookup in the provider
    entry = _lookup_in_provider(data, api_provider, model_id)
    if entry is not None:
        return entry

    # Proxy provider fallback: model_id may be "upstream_provider/model"
    # (e.g. provider="cachibot", model_id="openai/gpt-4o")
    if "/" in model_id:
        upstream_provider, upstream_model = model_id.split("/", 1)
        upstream_api = PROVIDER_MAP.get(upstream_provider, upstream_provider)
        entry = _lookup_in_provider(data, upstream_api, upstream_model)
        if entry is not None:
            return entry

    # Cross-provider search: for known proxy providers whose models live
    # under a different provider in models.dev (e.g. cachibot's "gpt-4o"
    # is really openai's "gpt-4o").
    if provider in _PROXY_PROVIDERS:
        for p_data in data.values():
            if not isinstance(p_data, dict):
                continue
            models = p_data.get("models", p_data)
            if not isinstance(models, dict):
                continue
            hit = models.get(model_id)
            if hit is not None:
                return dict(hit)
            base = _strip_to_base_model(model_id)
            if base is not None:
                hit = models.get(base)
                if hit is not None:
                    return dict(hit)

    return None


# ── Public API ──────────────────────────────────────────────────────────────


def get_model_rates(provider: str, model_id: str) -> dict[str, float] | None:
    """Return pricing dict for a model, or ``None`` if unavailable.

    Resolution is delegated to the pluggable :mod:`pricing` registry —
    by default the curated local KB (``infra/rates/*.json`` ``cost`` blocks)
    is consulted first, with models.dev as a fallback. The order can be
    changed via the ``pricing_source`` setting or by registering custom
    sources at runtime.

    Returned keys mirror models.dev cost fields (per 1M tokens):
    ``input``, ``output``, and optionally ``cache_read``, ``cache_write``,
    ``reasoning``.
    """
    from .pricing import resolve_rates

    return resolve_rates(provider, model_id)


def get_model_info(provider: str, model_id: str) -> dict[str, Any] | None:
    """Return full model metadata (cost, limits, capabilities), or ``None``."""
    return _lookup_model(provider, model_id)


def get_all_provider_models(provider: str) -> list[str]:
    """Return list of model IDs available for a provider."""
    data = _ensure_loaded()
    if data is None:
        return []

    api_provider = PROVIDER_MAP.get(provider, provider)
    provider_data = data.get(api_provider)
    if not isinstance(provider_data, dict):
        return []

    # models.dev nests actual models under a "models" key
    models = provider_data.get("models", provider_data)
    if not isinstance(models, dict):
        return []

    return list(models.keys())


def refresh_rates_cache(force: bool = False) -> bool:
    """Fetch fresh data from models.dev.

    Args:
        force: If ``True``, fetch even when the cache is still within TTL.

    Returns:
        ``True`` if fresh data was fetched and cached successfully.
    """
    global _data, _loaded

    with _lock:
        if not force and _cache_is_valid():
            return False

        fresh = _fetch_from_api()
        if fresh is not None:
            _data = fresh
            _write_cache(fresh)
            _loaded = True
            # Clear lifecycle cache so it's recomputed from fresh data
            with _lifecycle_lock:
                _lifecycle_cache.clear()
            return True

        return False


# ── Model Capabilities ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class ModelCapabilities:
    """Normalized capability metadata for an LLM model from models.dev.

    All fields default to ``None`` (unknown) so callers can distinguish
    "the model doesn't support X" from "we have no data about X".
    """

    supports_temperature: bool | None = None
    supports_tool_use: bool | None = None
    supports_structured_output: bool | None = None
    supports_vision: bool | None = None
    is_reasoning: bool | None = None
    context_window: int | None = None
    max_output_tokens: int | None = None
    modalities_input: tuple[str, ...] = ()
    modalities_output: tuple[str, ...] = ()
    api_type: str | None = None  # "openai", "anthropic", "google", "openai-compatible"
    tokens_param: str | None = None  # "max_tokens" or "max_completion_tokens"


# Capabilities KB loaded from per-provider JSON files in rates/
_RATES_DIR = Path(__file__).resolve().parent / "rates"


_ModelKey = tuple[str, str]


def _load_capabilities() -> tuple[dict[_ModelKey, ModelCapabilities], dict[_ModelKey, tuple[str, ...]]]:
    """Keep resolution policy separate from the capabilities serialized by discovery."""
    kb: dict[_ModelKey, ModelCapabilities] = {}
    prefer_local: dict[_ModelKey, tuple[str, ...]] = {}
    for json_file in sorted(_RATES_DIR.glob("*.json")):
        provider = json_file.stem
        raw: dict[str, dict[str, Any]] = json.loads(json_file.read_text(encoding="utf-8"))
        for model_id, entry in raw.items():
            kb[(provider, model_id)] = ModelCapabilities(
                supports_temperature=entry.get("supports_temperature"),
                supports_tool_use=entry.get("supports_tool_use"),
                supports_structured_output=entry.get("supports_structured_output"),
                supports_vision=entry.get("supports_vision"),
                is_reasoning=entry.get("is_reasoning"),
                context_window=entry.get("context_window"),
                max_output_tokens=entry.get("max_output_tokens"),
                modalities_input=tuple(entry.get("modalities_input", ())),
                modalities_output=tuple(entry.get("modalities_output", ())),
                api_type=entry.get("api_type"),
                tokens_param=entry.get("tokens_param"),
            )
            # Only pin documented exceptions to the live feed. See docs/model-capability-audit.md.
            if entry.get("prefer_local"):
                prefer_local[(provider, model_id)] = tuple(entry["prefer_local"])
    return kb, prefer_local


_CAPABILITIES_KB, _PREFER_LOCAL = _load_capabilities()


def _kb_providers(provider: str) -> tuple[str, ...]:
    """Prefer the local filename (bedrock, google_vertexai) over the models.dev namespace."""
    from ..drivers.provider_descriptors import PROVIDER_DESCRIPTOR_MAP

    descriptor = PROVIDER_DESCRIPTOR_MAP.get(provider)
    name = descriptor.alias_for if descriptor and descriptor.alias_for else provider
    upstream = PROVIDER_MAP.get(name, name)
    return (name,) if name == upstream else (name, upstream)


def _lookup_kb(provider: str, model_id: str) -> tuple[ModelCapabilities | None, tuple[str, ...]]:
    """Look up model in hardcoded capabilities knowledge base.

    Tries exact match first, then falls back to stripping date suffixes
    (e.g. ``claude-sonnet-4-20250514`` → ``claude-sonnet-4``).
    """
    providers = _kb_providers(provider)
    for name in (model_id, _strip_to_base_model(model_id)):
        if name is not None:
            for source in providers:
                key = (source, name)
                if key in _CAPABILITIES_KB:
                    return _CAPABILITIES_KB[key], _PREFER_LOCAL.get(key, ())
    return None, ()


def _parse_capabilities_from_entry(entry: dict[str, Any]) -> ModelCapabilities:
    """Parse a models.dev entry dict into a :class:`ModelCapabilities` instance."""
    # Boolean capabilities (True/False/None)
    supports_temperature: bool | None = None
    if "temperature" in entry:
        supports_temperature = bool(entry["temperature"])

    supports_tool_use: bool | None = None
    if "tool_call" in entry:
        supports_tool_use = bool(entry["tool_call"])

    supports_structured_output: bool | None = None
    if "structured_output" in entry:
        supports_structured_output = bool(entry["structured_output"])

    is_reasoning: bool | None = None
    if "reasoning" in entry:
        is_reasoning = bool(entry["reasoning"])

    # Modalities
    modalities = entry.get("modalities", {})
    modalities_input: tuple[str, ...] = ()
    modalities_output: tuple[str, ...] = ()
    if isinstance(modalities, dict):
        raw_in = modalities.get("input")
        if isinstance(raw_in, (list, tuple)):
            modalities_input = tuple(str(m) for m in raw_in)
        raw_out = modalities.get("output")
        if isinstance(raw_out, (list, tuple)):
            modalities_output = tuple(str(m) for m in raw_out)

    supports_vision: bool | None = None
    if modalities_input:
        supports_vision = "image" in modalities_input

    # Limits
    context_window: int | None = None
    max_output_tokens: int | None = None
    limits = entry.get("limit", {})
    if isinstance(limits, dict):
        ctx = limits.get("context")
        if ctx is not None:
            with contextlib.suppress(TypeError, ValueError):
                context_window = int(ctx)
        out = limits.get("output")
        if out is not None:
            with contextlib.suppress(TypeError, ValueError):
                max_output_tokens = int(out)

    return ModelCapabilities(
        supports_temperature=supports_temperature,
        supports_tool_use=supports_tool_use,
        supports_structured_output=supports_structured_output,
        supports_vision=supports_vision,
        is_reasoning=is_reasoning,
        context_window=context_window,
        max_output_tokens=max_output_tokens,
        modalities_input=modalities_input,
        modalities_output=modalities_output,
    )


def get_model_capabilities(provider: str, model_id: str) -> ModelCapabilities | None:
    """Return capability metadata for a model, or ``None`` if unavailable.

    Live data wins except for driver parameters and documented per-field
    exceptions. A partial live record can still use bundled limits and flags.
    """
    kb_entry, prefer_local = _lookup_kb(provider, model_id)
    entry = _lookup_model(provider, model_id)
    if entry is None:
        return kb_entry

    caps = _parse_capabilities_from_entry(entry)
    if kb_entry is None:
        return caps

    overrides: dict[str, Any] = {}
    for key in ("api_type", "tokens_param", "supports_temperature"):
        value = getattr(kb_entry, key)
        if value is not None:
            overrides[key] = value
    for key in ("context_window", "max_output_tokens", "supports_tool_use", "is_reasoning"):
        value = getattr(kb_entry, key)
        if value is not None and (key in prefer_local or getattr(caps, key) is None):
            overrides[key] = value
    return replace(caps, **overrides)


def get_kb_models_for_provider(provider: str) -> list[str]:
    """Return model IDs from the hardcoded capabilities KB for a provider.

    Used by discovery as a static fallback when no API list_models() is available.
    """
    providers = _kb_providers(provider)
    return list(dict.fromkeys(model_id for p, model_id in _CAPABILITIES_KB if p in providers))


# ── Model Lifecycle / Deprecation ──────────────────────────────────────────


def _compute_family_status(provider_api_name: str) -> dict[str, dict[str, Any]]:
    """Compute lifecycle status for every model of a provider from models.dev data.

    Groups models by ``family`` field, sorts each family by ``release_date``
    descending, and assigns statuses:

    - ``"current"`` — newest model in the family (or has ``"(latest)"`` marker).
    - ``"legacy"`` — >6 months old with a newer sibling.
    - ``"deprecated"`` — >18 months old with a newer sibling, or explicitly
      marked ``status: "deprecated"`` in models.dev.

    Returns a dict mapping ``model_id`` → lifecycle metadata dict with keys:
    ``status``, ``family``, ``release_date``, ``superseded_by``, ``end_of_support``.
    """
    from datetime import timedelta

    data = _ensure_loaded()
    if data is None:
        return {}

    provider_data = data.get(provider_api_name)
    if not isinstance(provider_data, dict):
        return {}

    models = provider_data.get("models", provider_data)
    if not isinstance(models, dict):
        return {}

    now = datetime.now(timezone.utc)

    # Build per-family lists: {family: [(model_id, entry, release_date, is_latest_marker), ...]}
    families: dict[str, list[tuple[str, dict[str, Any], datetime | None, bool]]] = {}
    for model_id, entry in models.items():
        if not isinstance(entry, dict):
            continue

        family = entry.get("family") or _infer_family(model_id)
        name = entry.get("name", "")
        is_latest_marker = "(latest)" in name.lower() if name else False

        release_date: datetime | None = None
        raw_date = entry.get("release_date")
        if raw_date:
            with contextlib.suppress(Exception):
                release_date = datetime.fromisoformat(str(raw_date).replace("Z", "+00:00"))
                if release_date.tzinfo is None:
                    release_date = release_date.replace(tzinfo=timezone.utc)

        families.setdefault(family, []).append((model_id, entry, release_date, is_latest_marker))

    result: dict[str, dict[str, Any]] = {}

    for family, members in families.items():
        # Sort by release_date descending (None dates go last)
        members.sort(key=lambda m: m[2] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)

        # Identify the "current" model: explicit (latest) marker wins, else newest by date
        current_idx = 0
        for i, (_, _, _, is_latest) in enumerate(members):
            if is_latest:
                current_idx = i
                break

        for i, (model_id, entry, release_date, _) in enumerate(members):
            # Check explicit status from models.dev
            explicit_status = entry.get("status")
            if isinstance(explicit_status, str) and explicit_status.lower() == "deprecated":
                status = "deprecated"
            elif i == current_idx:
                status = "current"
            elif release_date is not None:
                age = now - release_date
                has_newer = i > current_idx  # there's a newer sibling
                if has_newer and age > timedelta(days=548):  # ~18 months
                    status = "deprecated"
                elif has_newer and age > timedelta(days=183):  # ~6 months
                    status = "legacy"
                else:
                    status = "current"
            else:
                # No date info — if not the current one, mark as unknown
                status = "current" if i == current_idx else "unknown"

            # Compute superseded_by: next newer model in the family
            superseded_by: str | None = None
            if i > current_idx and i > 0:
                superseded_by = members[i - 1][0]

            # Estimate end_of_support for legacy/deprecated: release_date + 24 months
            end_of_support: str | None = None
            if status in ("legacy", "deprecated") and release_date is not None:
                eos = release_date + timedelta(days=730)  # ~24 months
                end_of_support = eos.strftime("%Y-%m-%d")

            result[model_id] = {
                "status": status,
                "family": family,
                "release_date": release_date.strftime("%Y-%m-%d") if release_date else None,
                "superseded_by": superseded_by,
                "end_of_support": end_of_support,
            }

    return result


def _infer_family(model_id: str) -> str:
    """Infer a family name from a model ID by stripping date/version suffixes.

    Examples:
    - ``claude-3-haiku-20240307`` → ``claude-3-haiku``
    - ``gpt-4o-2024-08-06`` → ``gpt-4o``
    - ``gemini-1.5-pro`` → ``gemini-1.5-pro``  (no suffix to strip)
    """
    import re

    # Strip trailing date patterns: -YYYYMMDD or -YYYY-MM-DD
    stripped = re.sub(r"-\d{4}-?\d{2}-?\d{2}$", "", model_id)
    return stripped


def get_model_lifecycle(provider: str, model_id: str) -> dict[str, Any] | None:
    """Return lifecycle/deprecation metadata for a model.

    Returns a dict with keys: ``status``, ``family``, ``release_date``,
    ``superseded_by``, ``end_of_support``.  Returns ``None`` for unknown models.

    Results are cached per-provider; call :func:`refresh_rates_cache` to clear.
    """
    api_provider = PROVIDER_MAP.get(provider, provider)

    with _lifecycle_lock:
        if api_provider not in _lifecycle_cache:
            _lifecycle_cache[api_provider] = _compute_family_status(api_provider)

    family_status = _lifecycle_cache.get(api_provider, {})

    # Exact match
    if model_id in family_status:
        return dict(family_status[model_id])

    # Try base model fallback (date-stripped)
    base = _strip_to_base_model(model_id)
    if base is not None and base in family_status:
        return dict(family_status[base])

    return None
