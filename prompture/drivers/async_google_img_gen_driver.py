"""Async Google Gemini and Imagen image generation driver. Requires the ``google-genai`` package."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import Any

from ..infra.cost_mixin import ImageCostMixin
from ..media.image import image_from_bytes
from . import _nano_banana
from .async_img_gen_base import AsyncImageGenDriver
from .google_img_gen_driver import GoogleImageGenDriver

logger = logging.getLogger(__name__)


class AsyncGoogleImageGenDriver(ImageCostMixin, AsyncImageGenDriver):
    """Async image generation via the Gemini and Imagen APIs."""

    supports_multiple = GoogleImageGenDriver.supports_multiple
    supports_size_variants = GoogleImageGenDriver.supports_size_variants
    supported_sizes = GoogleImageGenDriver.supported_sizes
    max_images = GoogleImageGenDriver.max_images

    IMAGE_PRICING = GoogleImageGenDriver.IMAGE_PRICING

    def __init__(self, api_key: str | None = None, model: str = _nano_banana.MODEL):
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        self.model = model
        self.supports_edit = model == _nano_banana.MODEL
        self.max_edit_images = 14 if self.supports_edit else 1
        if self.supports_edit:
            self.supports_multiple = False
            self.supports_size_variants = True
            self.supported_sizes = ["1K", "2K", "4K", "8K"]
            self.max_images = 1
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from google import genai

                self._client = genai.Client(api_key=self.api_key)
            except ImportError as exc:
                raise RuntimeError("google-genai package is not installed") from exc
        return self._client

    async def generate_image(self, prompt: str, options: dict[str, Any]) -> dict[str, Any]:
        """Generate image(s) using the Gemini or Imagen API (async).

        Args:
            prompt: Text description of the desired image.
            options: Supports ``n`` (1-4), ``model``.
        """
        client = self._get_client()
        from google.genai import types

        model = options.get("model", self.model)
        if model == _nano_banana.MODEL:
            response = await client.aio.models.generate_content(**_nano_banana.request(prompt, options))
            return _nano_banana.result(response, "google", options)
        n = min(options.get("n", 1), 4)

        config = types.GenerateImagesConfig(number_of_images=n)

        try:
            resp = await client.aio.models.generate_images(
                model=model,
                prompt=prompt,
                config=config,
            )
        except Exception as exc:
            exc_name = type(exc).__name__
            if "Blocked" in exc_name or "blocked" in str(exc).lower():
                raise ValueError(f"Prompt blocked by safety filter: {exc}") from exc
            raise

        images = []
        if resp.generated_images:
            for img in resp.generated_images:
                images.append(image_from_bytes(img.image.image_bytes, media_type="image/png"))

        cost = self._calculate_image_cost("google", model, n=len(images))

        return {
            "images": images,
            "meta": {
                "image_count": len(images),
                "size": "1024x1024",
                "revised_prompt": None,
                "cost": round(cost, 6),
                "model_name": f"google/{model}",
                "raw_response": {},
            },
        }

    async def edit_image(
        self, image: bytes | Sequence[bytes], prompt: str, options: dict[str, Any], *, mask: bytes | None = None
    ) -> dict[str, Any]:
        if options.get("model", self.model) != _nano_banana.MODEL:
            raise ValueError("Select gemini-nano-banana-3 for image editing")
        client = self._get_client()
        response = await client.aio.models.generate_content(**_nano_banana.request(prompt, options, image, mask))
        return _nano_banana.result(response, "google", options)
