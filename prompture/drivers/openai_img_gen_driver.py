"""OpenAI Images API generation and editing."""

from __future__ import annotations

import io
import logging
import os
import re
from collections.abc import Sequence
from typing import Any

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore[misc, assignment]

from ..infra.cost_mixin import ImageCostMixin
from ..media.image import image_from_base64, image_from_bytes
from .img_gen_base import ImageGenDriver, edit_images_list

logger = logging.getLogger(__name__)


def _image_options(options: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "quality",
        "output_format",
        "complexity",
        "background",
        "output_compression",
        "frame_count",
        "frame_duration_ms",
        "svg",
    )
    return {key: options[key] for key in keys if key in options}


def _image_mime(response: Any, options: dict[str, Any]) -> str:
    fmt = getattr(response, "output_format", None)
    if not isinstance(fmt, str):
        fmt = options.get("output_format", "png")
    return "image/svg+xml" if fmt == "svg" else f"image/{fmt}"


def _gpt_image_cost(response: Any) -> tuple[float, bool]:
    """Standard GPT Image 2.6 text/image input and image output USD."""
    usage = getattr(response, "usage", None)
    details = getattr(usage, "input_tokens_details", None)
    if details is None or not isinstance(getattr(usage, "output_tokens", None), int):
        return 0.0, False
    total = (details.text_tokens * 5 + details.image_tokens * 8 + usage.output_tokens * 30) / 1_000_000
    svg = getattr(response, "svg_usage", None)
    if svg is not None and isinstance(svg.model, str):
        from ..infra.model_rates import get_model_rates

        rates = get_model_rates("openai", svg.model)
        if not rates:
            return total, False
        total += (svg.input_tokens * rates["input"] + svg.output_tokens * rates["output"]) / 1_000_000
    return total, True


def _edit_request(
    driver_model: str, image: bytes | Sequence[bytes], prompt: str, options: dict[str, Any], mask: bytes | None
) -> dict[str, Any]:
    images = edit_images_list(image, 16)

    default_model = driver_model if str(driver_model).startswith("gpt-image") else "gpt-image-1"
    model = options.get("model") or default_model
    size = options.get("size", "1024x1024")
    n = options.get("n", 1)
    files = [(f"image{i}.png", io.BytesIO(data), "image/png") for i, data in enumerate(images, 1)]
    kwargs: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "image": files[0] if len(files) == 1 else files,
        "n": n,
        "size": size,
    }
    if mask is not None:
        kwargs["mask"] = ("mask.png", io.BytesIO(mask), "image/png")

    if model.startswith("gpt-image-2.6-"):
        kwargs.update(_image_options(options))
        if "markup" in options:
            kwargs["markup"] = options["markup"]
    return kwargs


class OpenAIImageGenDriver(ImageCostMixin, ImageGenDriver):
    """Image generation and edits via the OpenAI Images API."""

    supports_multiple = True
    supports_size_variants = True
    supports_edit = True
    # The images API takes up to 16 input pictures for a gpt-image edit.
    max_edit_images = 16
    supports_variation = True
    supported_sizes = [
        "256x256",
        "512x512",
        "1024x1024",
        "1536x1024",
        "1024x1536",
        "1792x1024",
        "1024x1792",
    ]
    max_images = 10

    IMAGE_PRICING = {
        "dall-e-3": {
            "1024x1024/standard": 0.04,
            "1024x1024/hd": 0.08,
            "1792x1024/standard": 0.08,
            "1792x1024/hd": 0.12,
            "1024x1792/standard": 0.08,
            "1024x1792/hd": 0.12,
        },
        "dall-e-2": {
            "256x256": 0.016,
            "512x512": 0.018,
            "1024x1024": 0.020,
        },
        # gpt-image-1 (and gpt-image-2 when OpenAI ships it) — token-priced in reality;
        # values below are per-image USD approximations published by OpenAI.
        "gpt-image-1": {
            "1024x1024/low": 0.011,
            "1024x1024/medium": 0.042,
            "1024x1024/high": 0.167,
            "1536x1024/low": 0.016,
            "1536x1024/medium": 0.063,
            "1536x1024/high": 0.25,
            "1024x1536/low": 0.016,
            "1024x1536/medium": 0.063,
            "1024x1536/high": 0.25,
            "default": 0.042,
        },
        "gpt-image-2": {
            "1024x1024/low": 0.011,
            "1024x1024/medium": 0.042,
            "1024x1024/high": 0.167,
            "default": 0.042,
        },
    }

    def __init__(self, api_key: str | None = None, model: str = "gpt-image-2.6-flare"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        self.supports_variation = not model.startswith("gpt-image-2.6-")
        if OpenAI is not None:
            self.client = OpenAI(api_key=self.api_key)
        else:
            self.client = None

    @staticmethod
    def _download_image(url: str) -> bytes:
        """Fetch image bytes from a result URL.

        The images API returns a ``url`` (not base64) unless
        ``response_format='b64_json'`` is requested — and current models
        reject that parameter outright. So URL results are downloaded here to
        keep a single ``{images, meta}`` contract for callers.
        """
        import httpx

        resp = httpx.get(url, timeout=60.0)
        resp.raise_for_status()
        return resp.content

    @staticmethod
    def _unknown_param(exc) -> str | None:
        """Return the parameter name from an OpenAI ``unknown_parameter`` 400, else None.

        OpenAI periodically drops parameters from the images API per model
        (e.g. dall-e-3 no longer accepts ``response_format`` or ``style``).
        """
        code = getattr(exc, "code", None)
        param = getattr(exc, "param", None)
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            code = code or body.get("code")
            param = param or body.get("param")
        if code == "unknown_parameter" and param:
            return str(param)
        msg = str(getattr(exc, "message", "") or exc)
        if "unknown parameter" in msg.lower():
            m = re.search(r"'([^']+)'", msg)
            if m:
                return m.group(1)
        return None

    # Core params that must never be stripped by the self-heal retry below.
    _REQUIRED_GEN_PARAMS = frozenset({"model", "prompt", "n", "size"})

    def _generate(self, **kwargs):
        """``images.generate`` that self-heals against OpenAI dropping params.

        If the API rejects a parameter as unknown (e.g. ``style`` on dall-e-3),
        that param is stripped and the call retried, leaving required params
        intact. Bounded by the number of optional params, so it can't loop.
        """
        from openai import BadRequestError

        while True:
            try:
                return self.client.images.generate(**kwargs)
            except BadRequestError as exc:
                param = self._unknown_param(exc)
                if (
                    not kwargs.get("model", "").startswith("gpt-image-2.6-")
                    and param
                    and param in kwargs
                    and param not in self._REQUIRED_GEN_PARAMS
                ):
                    logger.warning("OpenAI rejected image param %r; retrying without it", param)
                    kwargs.pop(param, None)
                    continue
                raise

    def _collect_images(self, data: Any, media_type: str = "image/png") -> tuple[list, str | None]:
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
                images.append(image_from_bytes(self._download_image(url), media_type=media_type))
            revised = getattr(item, "revised_prompt", None)
            if revised and revised_prompt is None:
                revised_prompt = revised
        return images, revised_prompt

    def generate_image(self, prompt: str, options: dict[str, Any]) -> dict[str, Any]:
        """Generate image(s) using OpenAI DALL-E API.

        Args:
            prompt: Text description of the desired image.
            options: Supports ``size`` (e.g. "1024x1024"), ``quality`` ("standard"/"hd"),
                     ``style`` ("vivid"/"natural"), ``n`` (number of images), ``model``.
        """
        if self.client is None:
            raise RuntimeError("openai package (>=1.0.0) is not installed")

        model = options.get("model", self.model)
        is_gpt_image = model.startswith("gpt-image")
        is_dalle3 = "dall-e-3" in model

        size = options.get("size", "1024x1024")
        # gpt-image-* uses low/medium/high/auto; DALL-E 3 uses standard/hd; DALL-E 2 ignores quality.
        default_quality = "high" if is_gpt_image else "standard"
        quality = options.get("quality", default_quality)
        n = options.get("n", 1)

        images = []
        revised_prompt = None

        # DALL-E 3 only supports n=1, so we loop for multiple images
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
                # gpt-image-* always return b64; response_format is rejected.
                kwargs["quality"] = quality
            elif is_dalle3:
                # DALL·E 3 takes quality. It no longer accepts response_format
                # or style (rejected like gpt-image-*); style is dropped here
                # and any returned URL is downloaded in _collect_images. The
                # _generate retry strips anything else OpenAI later rejects.
                kwargs["quality"] = quality
            # dall-e-2: no extra kwargs; response_format intentionally omitted.

            if model.startswith("gpt-image-2.6-"):
                kwargs.update(_image_options(options))
            resp = self._generate(**kwargs)

            batch_images, batch_revised = self._collect_images(resp.data, _image_mime(resp, options))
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

    # ------------------------------------------------------------------
    # Editing
    # ------------------------------------------------------------------

    _VARIATION_SIZES = {"256x256", "512x512", "1024x1024"}

    def _safe_cost(self, model: str, size: str, n: int, quality: str = "standard") -> float:
        try:
            return round(self._calculate_image_cost("openai", model, size=size, quality=quality, n=n), 6)
        except Exception:  # pragma: no cover - pricing table gaps shouldn't break a call
            return 0.0

    def _result(self, data: Any, model: str, size: str, n: int) -> dict[str, Any]:
        images, _ = self._collect_images(data)
        return {
            "images": images,
            "meta": {
                "image_count": len(images),
                "size": size,
                "revised_prompt": None,
                "cost": self._safe_cost(model, size, n),
                "model_name": f"openai/{model}",
                "raw_response": {},
            },
        }

    def edit_image(
        self,
        image: bytes | Sequence[bytes],
        prompt: str,
        options: dict[str, Any],
        *,
        mask: bytes | None = None,
    ) -> dict[str, Any]:
        """Edit an image with an instruction.

        ``image`` is one picture, or several (up to ``max_edit_images``) for an
        edit that combines them: "put the product from the second image into
        the first". The model is ``options["model"]``, else this driver's own
        model when it is a gpt-image model, else gpt-image-1.
        """
        if self.client is None:
            raise RuntimeError("openai package (>=1.0.0) is not installed")

        kwargs = _edit_request(self.model, image, prompt, options, mask)
        model, size, n = kwargs["model"], kwargs["size"], kwargs["n"]
        resp = self.client.images.edit(**kwargs)
        if model.startswith("gpt-image-2.6-"):
            images, revised = self._collect_images(resp.data, _image_mime(resp, options))
            cost, complete = _gpt_image_cost(resp)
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
        return self._result(resp.data, model, size, n)

    def create_variation(self, image: bytes, options: dict[str, Any]) -> dict[str, Any]:
        """Produce variation(s) of an image. Only DALL·E 2 supports this."""
        if self.client is None:
            raise RuntimeError("openai package (>=1.0.0) is not installed")

        if options.get("model", self.model).startswith("gpt-image-2.6-"):
            raise ValueError("GPT Image 2.6 supports edits; use edit_image to modify an image")
        model = "dall-e-2"  # the only OpenAI model with a variations endpoint
        size = options.get("size", "1024x1024")
        if size not in self._VARIATION_SIZES:
            size = "1024x1024"
        n = options.get("n", 1)

        resp = self.client.images.create_variation(
            model=model,
            image=("image.png", io.BytesIO(image), "image/png"),
            n=n,
            size=size,
        )
        return self._result(resp.data, model, size, n)
