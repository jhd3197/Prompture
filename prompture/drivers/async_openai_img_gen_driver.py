"""Asynchronous OpenAI Images API generation and editing."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import Any

try:
    from openai import AsyncOpenAI
except ImportError:
    AsyncOpenAI = None  # type: ignore[misc, assignment]

from ..infra.cost_mixin import ImageCostMixin
from ..media.image import image_from_base64, image_from_bytes
from .async_img_gen_base import AsyncImageGenDriver
from .openai_img_gen_driver import OpenAIImageGenDriver, _edit_request, _gpt_image_cost, _image_mime, _image_options

logger = logging.getLogger(__name__)


class AsyncOpenAIImageGenDriver(ImageCostMixin, AsyncImageGenDriver):
    """Asynchronous OpenAI image generation and edits."""

    supports_edit = True
    max_edit_images = 16
    supports_multiple = OpenAIImageGenDriver.supports_multiple
    supports_size_variants = OpenAIImageGenDriver.supports_size_variants
    supported_sizes = OpenAIImageGenDriver.supported_sizes
    max_images = OpenAIImageGenDriver.max_images

    IMAGE_PRICING = OpenAIImageGenDriver.IMAGE_PRICING

    def __init__(self, api_key: str | None = None, model: str = "gpt-image-2.6-flare"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        if AsyncOpenAI is not None:
            self.client = AsyncOpenAI(api_key=self.api_key)
        else:
            self.client = None

    @staticmethod
    async def _download_image(url: str) -> bytes:
        """Fetch image bytes from a result URL (returned when response_format
        isn't requested — which current models reject anyway)."""
        import httpx

        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.content

    async def _generate(self, **kwargs):
        """``images.generate`` (async) that self-heals against OpenAI dropping
        params: strips any parameter reported as unknown and retries, keeping
        required params intact."""
        from openai import BadRequestError

        required = OpenAIImageGenDriver._REQUIRED_GEN_PARAMS
        while True:
            try:
                return await self.client.images.generate(**kwargs)
            except BadRequestError as exc:
                param = OpenAIImageGenDriver._unknown_param(exc)
                if (
                    not kwargs.get("model", "").startswith("gpt-image-2.6-")
                    and param
                    and param in kwargs
                    and param not in required
                ):
                    logger.warning("OpenAI rejected image param %r; retrying without it", param)
                    kwargs.pop(param, None)
                    continue
                raise

    async def _collect_images(self, data: Any, media_type: str = "image/png") -> tuple[list, str | None]:
        """Normalize an images response, whether it carries ``b64_json`` or a ``url``."""
        images: list = []
        revised_prompt: str | None = None
        for item in data:
            b64 = getattr(item, "b64_json", None)
            if b64:
                images.append(image_from_base64(b64, media_type=media_type))
            else:
                url = getattr(item, "url", None)
                if not url:
                    raise RuntimeError("OpenAI image response contained neither b64_json nor url")
                images.append(image_from_bytes(await self._download_image(url), media_type=media_type))
            revised = getattr(item, "revised_prompt", None)
            if revised and revised_prompt is None:
                revised_prompt = revised
        return images, revised_prompt

    async def generate_image(self, prompt: str, options: dict[str, Any]) -> dict[str, Any]:
        """Generate image(s) using OpenAI DALL-E API (async).

        Args:
            prompt: Text description of the desired image.
            options: Supports ``size``, ``quality``, ``style``, ``n``, ``model``.
        """
        if self.client is None:
            raise RuntimeError("openai package (>=1.0.0) is not installed")

        model = options.get("model", self.model)
        is_gpt_image = model.startswith("gpt-image")
        is_dalle3 = "dall-e-3" in model

        size = options.get("size", "1024x1024")
        default_quality = "high" if is_gpt_image else "standard"
        quality = options.get("quality", default_quality)
        n = options.get("n", 1)

        images = []
        revised_prompt = None

        batch_size = 1 if is_dalle3 else n

        usage_cost = 0.0
        usage_complete = True
        remaining = n
        while remaining > 0:
            batch_n = min(batch_size, remaining) if is_dalle3 else remaining

            kwargs: dict[str, Any] = {
                "model": model,
                "prompt": prompt,
                "n": batch_n,
                "size": size,
            }
            if is_gpt_image:
                kwargs["quality"] = quality
            elif is_dalle3:
                # DALL·E 3 no longer accepts response_format or style (rejected
                # like gpt-image-*); style is dropped and any returned URL is
                # downloaded. _generate strips anything else OpenAI rejects.
                kwargs["quality"] = quality
            # dall-e-2: no extra kwargs; response_format intentionally omitted.

            if model.startswith("gpt-image-2.6-"):
                kwargs.update(_image_options(options))
            resp = await self._generate(**kwargs)

            batch_images, batch_revised = await self._collect_images(resp.data, _image_mime(resp, options))
            images.extend(batch_images)
            if batch_revised and revised_prompt is None:
                revised_prompt = batch_revised

            if model.startswith("gpt-image-2.6-"):
                part_cost, complete = _gpt_image_cost(resp)
                usage_complete = usage_complete and complete
                usage_cost += part_cost
            remaining -= batch_n

        cost = (
            usage_cost
            if model.startswith("gpt-image-2.6-")
            else self._calculate_image_cost("openai", model, size=size, quality=quality, n=n)
        )

        return {
            "images": images,
            "meta": {
                "image_count": len(images),
                "size": size,
                "revised_prompt": revised_prompt,
                "cost": round(cost, 6),
                **(
                    {"cost_status": "estimated" if usage_complete else "partial"}
                    if model.startswith("gpt-image-2.6-")
                    else {}
                ),
                "model_name": f"openai/{model}",
                "raw_response": {},
            },
        }

    async def edit_image(
        self, image: bytes | Sequence[bytes], prompt: str, options: dict[str, Any], *, mask: bytes | None = None
    ) -> dict[str, Any]:
        if self.client is None:
            raise RuntimeError("OpenAI client is not configured")
        kwargs = _edit_request(self.model, image, prompt, options, mask)
        resp = await self.client.images.edit(**kwargs)
        images, revised = await self._collect_images(resp.data, _image_mime(resp, options))
        model, size = kwargs["model"], kwargs["size"]
        if model.startswith("gpt-image-2.6-"):
            cost, complete = _gpt_image_cost(resp)
        else:
            cost, complete = self._calculate_image_cost("openai", model, size=size, n=len(images)), True
        return {
            "images": images,
            "meta": {
                "image_count": len(images),
                "size": size,
                "revised_prompt": revised,
                "model_name": f"openai/{model}",
                "cost": round(cost or 0, 6),
                "cost_status": "estimated" if complete else "partial",
                "raw_response": {},
            },
        }
