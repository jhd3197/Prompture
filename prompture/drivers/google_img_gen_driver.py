"""Google Gemini and Imagen image generation driver. Requires the ``google-genai`` package."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import Any

from ..infra.cost_mixin import ImageCostMixin
from ..media.image import image_from_bytes
from . import _nano_banana
from .img_gen_base import ImageGenDriver

logger = logging.getLogger(__name__)


class GoogleImageGenDriver(ImageCostMixin, ImageGenDriver):
    """Image generation via the Gemini and Imagen APIs."""

    supports_multiple = True
    supports_size_variants = False
    supported_sizes = ["1024x1024"]
    max_images = 4

    IMAGE_PRICING = {
        "imagen-3.0-generate-002": {"default": 0.04},
        "imagen-3.0-fast-generate-001": {"default": 0.02},
    }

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

    def generate_image(self, prompt: str, options: dict[str, Any]) -> dict[str, Any]:
        """Generate image(s) using the Gemini or Imagen API.

        Args:
            prompt: Text description of the desired image.
            options: Supports ``n`` (1-4), ``model``.
        """
        client = self._get_client()
        from google.genai import types

        model = options.get("model", self.model)
        if model == _nano_banana.MODEL:
            response = client.models.generate_content(**_nano_banana.request(prompt, options))
            return _nano_banana.result(response, "google", options)
        n = min(options.get("n", 1), 4)

        config = types.GenerateImagesConfig(number_of_images=n)

        try:
            resp = client.models.generate_images(
                model=model,
                prompt=prompt,
                config=config,
            )
        except Exception as exc:
            # Handle safety-blocked prompts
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

    def edit_image(
        self, image: bytes | Sequence[bytes], prompt: str, options: dict[str, Any], *, mask: bytes | None = None
    ) -> dict[str, Any]:
        if options.get("model", self.model) != _nano_banana.MODEL:
            raise ValueError("Select gemini-nano-banana-3 for image editing")
        client = self._get_client()
        response = client.models.generate_content(**_nano_banana.request(prompt, options, image, mask))
        return _nano_banana.result(response, "google", options)
