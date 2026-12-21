"""Media generation pricing + a public cost-quote function (G16).

LLM pricing is per-token and lives in :mod:`prompture.infra.pricing` /
``rates/*.json`` (``cost: {input, output}``). Media pricing is shaped
differently — per image, per second of video, per character of TTS, or a flat
per-job charge — so it has its own curated source (``media_rates.json``) and
its own quote function.

:func:`estimate_media_cost` is the ``calculate_dynamic_cost`` equivalent a studio
calls *before* running a node to show a price / enforce a budget, without
instantiating a driver or holding a key. Rates are extensible at runtime via
:func:`register_media_rate`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_MEDIA_RATES_PATH = Path(__file__).parent / "media_rates.json"

_file_cache: dict[str, dict[str, Any]] | None = None
_runtime_rates: dict[str, dict[str, Any]] = {}

__all__ = [
    "estimate_media_cost",
    "get_media_rate",
    "load_media_pricing",
    "quote_media_cost",
    "register_media_rate",
]


def _norm(model_str: str) -> str:
    key = (model_str or "").strip().lower()
    provider, _, model = key.partition("/")
    if model == "gemini-nano-banana-3" and provider in {"gemini", "vertex", "vertexai", "vertex_ai", "google_vertexai"}:
        return "google/" + model
    return key


def load_media_pricing(*, reload: bool = False) -> dict[str, dict[str, Any]]:
    """Load (and cache) the curated media rate table from ``media_rates.json``."""
    global _file_cache
    if _file_cache is None or reload:
        try:
            raw = json.loads(_MEDIA_RATES_PATH.read_text(encoding="utf-8"))
            _file_cache = {_norm(k): v for k, v in raw.items() if isinstance(v, dict) and not k.startswith("_")}
        except Exception:  # pragma: no cover - defensive
            logger.warning("Failed to load media pricing from %s", _MEDIA_RATES_PATH)
            _file_cache = {}
    return _file_cache


def register_media_rate(model_str: str, rate: dict[str, Any]) -> None:
    """Add or override a media rate at runtime (keyed by ``provider/model``)."""
    _runtime_rates[_norm(model_str)] = dict(rate)


def get_media_rate(model_str: str) -> dict[str, Any] | None:
    """Return the rate dict for ``provider/model`` (or a bare id), else ``None``.

    Runtime-registered rates take precedence over the file table. A bare id
    (no ``/``) matches any entry whose model segment equals it.
    """
    key = _norm(model_str)
    if key in _runtime_rates:
        return dict(_runtime_rates[key])
    table = load_media_pricing()
    if key in table:
        return dict(table[key])
    if "/" not in key:
        for k, v in {**table, **_runtime_rates}.items():
            if k.split("/", 1)[-1] == key:
                return dict(v)
    return None


def quote_media_cost(
    model_str: str,
    params: dict[str, Any] | None = None,
    **overrides: Any,
) -> float | None:
    """Quote the USD cost of a media generation before running it.

    Recognized params (via *params* dict and/or keyword *overrides*):
    ``n`` / ``num_images`` (count), ``duration_seconds`` / ``duration`` (video),
    ``characters`` (TTS), ``resolution`` (selects a resolution-specific
    per-second rate when present). Returns ``None`` when no rate or tier is known.
    Nano Banana quotes cover image output. Token charges may apply separately.
    """
    p: dict[str, Any] = {**(params or {}), **overrides}
    rate = get_media_rate(model_str)
    if not rate:
        return None

    n = int(p.get("n", p.get("num_images", 1)) or 1)
    duration = float(p.get("duration_seconds", p.get("duration", 0)) or 0)
    characters = int(p.get("characters", 0) or 0)
    resolution = p.get("resolution")

    cost = 0.0
    per_sec_by_res = rate.get("per_second_by_resolution")
    if duration > 0 and resolution and isinstance(per_sec_by_res, dict) and resolution in per_sec_by_res:
        cost += float(per_sec_by_res[resolution]) * duration * n
    elif duration > 0 and "per_second" in rate:
        cost += float(rate["per_second"]) * duration * n
    if tiers := rate.get("per_image_by_resolution"):
        if "per_svg" in rate and p.get("output_format") == "svg":
            return round(float(rate["per_svg"]) * n, 6)
        size = p.get("image_size") or p.get("size")
        if size and ":" not in str(size) and str(size).lower() != "auto":
            resolution = resolution or size
        if "per_svg" in rate:
            ratio = p.get("ratio") or p.get("aspect_ratio") or size
            if ratio and (":" in str(ratio) or "x" in str(ratio)):
                try:
                    w, h = map(int, str(ratio).replace("x", ":").split(":"))
                except ValueError:
                    return None
                if min(w, h) >= 128:
                    pixels = w * h
                    resolution = (
                        "1K"
                        if pixels < 2_000_000
                        else "2K"
                        if pixels < 8_000_000
                        else "4K"
                        if pixels < 32_000_000
                        else "8K"
                    )
        tier = str(resolution or rate.get("default_resolution", "1K")).upper()
        if tier not in tiers:
            return None
        cost += float(tiers[tier]) * n
        cost += float(rate.get("per_search", 0)) * bool(p.get("enable_web_search"))
        references = p.get("reference_count", len(p.get("images_list") or []))
        cost += float(rate.get("per_reference", 0)) * references
    elif "per_image" in rate:
        cost += float(rate["per_image"]) * n
    if characters > 0 and "per_character" in rate:
        cost += float(rate["per_character"]) * characters
    if cost == 0.0 and "per_job" in rate:
        cost += float(rate["per_job"]) * n

    return round(cost, 6)


def estimate_media_cost(model_str: str, params: dict[str, Any] | None = None, **overrides: Any) -> float:
    """Numeric compatibility API. Use quote_media_cost to distinguish missing rates from zero."""
    return quote_media_cost(model_str, params, **overrides) or 0.0
