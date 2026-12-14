"""Muapi.ai aggregator driver (async) — thin subclass of the async aggregator base."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..infra.cost_mixin import ImageCostMixin, VideoCostMixin
from .async_aggregator_base import (
    AsyncAggregatorImageDriver,
    AsyncAggregatorLipsyncDriver,
    AsyncAggregatorMusicDriver,
    AsyncAggregatorVideoDriver,
)
from .img_gen_base import edit_images_list
from .muapi_aggregator_driver import _MuapiMixin


class AsyncMuapiImageGenDriver(ImageCostMixin, _MuapiMixin, AsyncAggregatorImageDriver):
    """Async image generation + i2i editing via Muapi."""

    IMAGE_PRICING: dict[str, dict[str, float]] = {}

    @property
    def max_edit_images(self) -> int:
        return 14 if self.model in {"nano-banana-3", "nano-banana-3-edit"} else 1

    async def edit_image(
        self, image: bytes | Sequence[bytes], prompt: str, options: dict[str, Any], *, mask: bytes | None = None
    ) -> dict[str, Any]:
        if options.get("model", self.model) not in {"nano-banana-3", "nano-banana-3-edit"}:
            return await super().edit_image(image, prompt, options, mask=mask)
        from ._nano_banana import binary_mask

        self._require_key()
        inputs = edit_images_list(image, 13 if mask else 14)
        prepared = {**options, "model": "nano-banana-3-edit"}
        if mask is not None:
            if any(options.get(key, "auto") != "auto" for key in ("size", "background")) or options.get("video_url"):
                raise ValueError("Masked edits require automatic size and background and cannot take video input")
            prepared["mask_url"] = await self.upload_file(binary_mask(mask, inputs[0]), filename="mask.png")
        prepared["images_list"] = [await self.upload_file(source, filename="input.png") for source in inputs]
        return await self.generate_image(prompt, prepared)


class AsyncMuapiVideoGenDriver(VideoCostMixin, _MuapiMixin, AsyncAggregatorVideoDriver):
    """Async video generation via Muapi."""

    VIDEO_PRICING: dict[str, dict[str, Any]] = {}


class AsyncMuapiLipsyncDriver(_MuapiMixin, AsyncAggregatorLipsyncDriver):
    """Async lipsync via Muapi."""


class AsyncMuapiMusicGenDriver(_MuapiMixin, AsyncAggregatorMusicDriver):
    """Async music generation via Muapi."""
