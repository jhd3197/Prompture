"""Gemini Nano Banana 3 generateContent requests shared by Google and Vertex."""

from __future__ import annotations

import io
from collections.abc import Sequence
from typing import Any

from ..infra.media_pricing import estimate_media_cost
from ..media.image import _guess_media_type_from_bytes, image_from_bytes
from .img_gen_base import edit_images_list

MODEL = "gemini-nano-banana-3"
IMAGE_SIZES = ("1K", "2K", "4K", "8K")


def binary_mask(mask: bytes, base_image: bytes) -> bytes:
    """Convert Prompture's transparent editable pixels to Gemini white pixels."""
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(mask)) as source, Image.open(io.BytesIO(base_image)) as base:
        if source.size != base.size or "A" not in source.getbands():
            raise ValueError("Provide an alpha mask matching the base image dimensions")
        editable = ImageOps.invert(source.getchannel("A")).point(lambda x: 255 if x == 255 else 0)
        encoded = io.BytesIO()
        editable.save(encoded, format="PNG")
    return encoded.getvalue()


def request(
    prompt: str, options: dict[str, Any], image: bytes | Sequence[bytes] | None = None, mask: bytes | None = None
) -> dict[str, Any]:
    from google.genai import types

    if options.get("n", options.get("num_images", 1)) != 1:
        raise ValueError("Nano Banana generates one composition per request")
    config = {k: options[k] for k in ("aspect_ratio", "image_size", "background", "task") if k in options}
    if size := options.get("size"):
        if ":" in size:
            config.setdefault("aspect_ratio", size)
        else:
            config.setdefault("image_size", size)
    image_size = config.get("image_size", "1K")
    if image_size not in IMAGE_SIZES:
        dimensions = str(image_size).split("x")
        if len(dimensions) != 2 or not all(v.isdecimal() for v in dimensions) or "aspect_ratio" in config:
            raise ValueError("Use 1K/2K/4K/8K or custom pixel dimensions without an aspect ratio")
        width, height = map(int, dimensions)
        if not (512**2 <= width * height <= 2048**2 and max(width, height) <= 8 * min(width, height)):
            raise ValueError("Custom dimensions must be 0.26 to 4.2 MP with an aspect ratio between 1:8 and 8:1")
    needs_metadata = bool({"task", "background"} & config.keys()) or mask is not None
    if needs_metadata and (
        "task" not in types.ImageConfig.model_fields or "image_metadata" not in types.Part.model_fields
    ):
        raise RuntimeError("Nano Banana image operations require google-genai>=3.8.0")
    parts = []
    if image is not None:
        inputs = edit_images_list(image, 14)
        for data in inputs:
            parts.append({"inline_data": {"data": data, "mime_type": _guess_media_type_from_bytes(data)}})
        if mask is not None:
            if len(inputs) != 1:
                raise ValueError("A masked edit requires exactly one base image")
            parts[0]["image_metadata"] = {"reference_type": "BASE_IMAGE"}
            parts.append(
                {
                    "inline_data": {"mime_type": "image/png", "data": binary_mask(mask, inputs[0])},
                    "image_metadata": {"reference_type": "MASK"},
                }
            )
    parts.append({"text": prompt})
    generation = {"response_modalities": ["TEXT", "IMAGE"], "image_config": config}
    if level := options.get("thinking_level"):
        if level.lower() not in ("minimal", "medium", "high"):
            raise ValueError("Nano Banana thinking_level must be minimal, medium or high")
        generation["thinking_config"] = {"thinking_level": level.upper()}
    if options.get("tools"):
        generation["tools"] = options["tools"]
    return {
        "model": MODEL,
        "contents": [types.Content(role="user", parts=parts)],
        "config": types.GenerateContentConfig(**generation),
    }


def result(response: Any, provider: str, options: dict[str, Any]) -> dict[str, Any]:
    images = []
    captions = []
    candidates = response.candidates or []
    content = candidates[0].content if candidates else None
    for part in (content.parts or []) if content else []:
        if getattr(part, "thought", False):
            continue
        if part.inline_data and part.inline_data.data:
            images.append(image_from_bytes(part.inline_data.data, media_type=part.inline_data.mime_type))
        elif part.text:
            captions.append(part.text)
    if not images:
        raise ValueError("Gemini returned no output image (blocked or text-only response)")
    size = options.get("image_size") or options.get("size") or "1K"
    if ":" in size:
        size = "1K"
    usage = getattr(response, "usage_metadata", None)
    prompt = getattr(usage, "prompt_token_count", 0) or 0
    generated = getattr(usage, "candidates_token_count", 0) or 0
    thinking = getattr(usage, "thoughts_token_count", 0) or 0
    details = getattr(usage, "candidates_tokens_details", None) or []
    image_tokens = sum(d.token_count or 0 for d in details if d.modality == "IMAGE")
    if image_tokens:
        cost = (prompt * 1.5 + (max(0, generated - image_tokens) + thinking) * 7.5 + image_tokens * 30) / 1_000_000
    else:
        cost = (estimate_media_cost(f"google/{MODEL}", resolution=size) if len(images) == 1 else 0) + (
            prompt * 1.5 + thinking * 7.5
        ) / 1_000_000
    return {
        "images": images,
        "meta": {
            "image_count": len(images),
            "size": size,
            "model_name": f"{provider}/{MODEL}",
            "revised_prompt": None,
            "text": "\n".join(captions),
            "prompt_tokens": prompt,
            "completion_tokens": generated + thinking,
            "total_tokens": prompt + generated + thinking,
            "cost": round(cost, 6),
            "cost_estimated": not bool(image_tokens) or bool(options.get("tools")),
            "raw_response": {},
        },
    }
