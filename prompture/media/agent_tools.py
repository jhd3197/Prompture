"""Expose Prompture's media generation as agent-callable tools.

Wraps the image/video drivers and the job-resume API as
:class:`~prompture.agents.tools_schema.ToolDefinition` objects so an agent (the
canvas design loop, a workflow Architect, a chat agent) can *call generation*
the same way it calls any other tool. Functions are URL/asset oriented — they
return hosted URLs rather than inline base64 — matching how a studio addresses
assets across turns.

Usage::

    from prompture.agents import ToolRegistry
    from prompture.media.agent_tools import register_media_tools

    registry = register_media_tools(ToolRegistry())
    # registry now exposes: generate_image, edit_image, generate_video,
    #                       generate_music, resume_media_job, list_media_models,
    #                       transcribe_media, summarize_media
"""

from __future__ import annotations

import base64
from typing import Any

from ..agents.tools_schema import ToolDefinition, ToolRegistry, tool_from_function
from ..capabilities.http import safe_get
from .hosting import host_media

__all__ = [
    "edit_image",
    "generate_image",
    "generate_music",
    "generate_video",
    "list_media_models",
    "media_tool_definitions",
    "register_media_tools",
    "resume_media_job",
    "summarize_media",
    "transcribe_media",
]


def _payload(response: dict[str, Any], key: str) -> dict[str, Any]:
    items = response.get(key, []) or []
    urls = []
    for item in items:
        if url := getattr(item, "url", None):
            urls.append(url)
        elif key == "images" and getattr(item, "data", None):
            urls.append(host_media(base64.b64decode(item.data), media_type=item.media_type))
    meta = response.get("meta", {})
    return {
        "urls": urls,
        "model": meta.get("model_name"),
        "cost": meta.get("cost"),
        "request_id": meta.get("request_id"),
        "status": meta.get("status", "completed"),
        "job_handle": meta.get("job_handle"),
    }


def _image_options(model: str, aspect_ratio: str, n: int) -> dict[str, Any]:
    from ..infra.discovery import get_image_model_controls

    if n < 1:
        raise ValueError("n must be positive")
    provider, _, model_id = model.lower().partition("/")
    if provider in {"runway", "openai"}:
        controls = get_image_model_controls(model.lower())
        if n > controls["max_n"] or (provider == "runway" and model_id != "nano_banana_3" and n != 1):
            raise ValueError(f"Unsupported output count for {model}")
        sizes = {item["ratio"]: item["value"] for item in controls["sizes"]}
        if provider == "openai" and model_id.startswith("gpt-image"):
            sizes = {"1:1": "1024x1024", "3:2": "1536x1024", "2:3": "1024x1536"}
        size = sizes.get(aspect_ratio)
        if not size:
            raise ValueError(f"Unsupported aspect ratio for {model}. Choose from {sorted(sizes)}")
        return {controls["size_param"]: size, "n": n}
    count_key = (
        "n"
        if provider in {"google", "gemini", "vertex_ai", "google_vertexai", "vertex", "vertexai", "kling", "grok"}
        else "num_images"
    )
    return {"aspect_ratio": aspect_ratio, count_key: n}


def generate_image(model: str, prompt: str, aspect_ratio: str = "1:1", n: int = 1) -> dict[str, Any]:
    """Generate image(s) from a text prompt and return URLs (local file URLs for inline results by default).

    Args:
        model: A ``provider/model`` string, e.g. ``"muapi/nano-banana-pro"`` or ``"openai/dall-e-3"``.
        prompt: Text description of the desired image.
        aspect_ratio: Output aspect ratio such as ``"1:1"``, ``"16:9"``, or ``"9:16"``.
        n: Number of images to generate.

    Returns:
        A dict with ``urls`` (list of image URLs), ``model``, and ``cost``.
    """
    from ..drivers.img_gen_registry import get_img_gen_driver_for_model

    drv = get_img_gen_driver_for_model(model)
    res = drv.generate_image(prompt, _image_options(model, aspect_ratio, n))
    return _payload(res, "images")


def edit_image(model: str, image_url: str, prompt: str) -> dict[str, Any]:
    """Edit an existing image (image-to-image) given its URL and an instruction.

    Args:
        model: A ``provider/model`` string for an edit-capable model, e.g. ``"muapi/seedream-edit"``.
        image_url: A publicly fetchable URL of the source image.
        prompt: Instruction describing the change to make.

    Returns:
        A dict with ``urls`` (list of result image URLs), ``model``, and ``cost``.
    """
    from ..drivers.img_gen_registry import get_img_gen_driver_for_model

    drv = get_img_gen_driver_for_model(model)
    provider, _, model_id = model.lower().partition("/")
    if provider == "muapi" and model_id not in {"nano-banana-3", "nano-banana-3-edit"}:
        # URL-native aggregator endpoints fetch the image themselves.
        res = drv.edit_image(b"", prompt, {"image_url": image_url})
    elif provider == "runway" and model_id == "nano_banana_3":
        res = drv.generate_image(prompt, {"reference_images": [{"uri": image_url}]})
    else:
        source = safe_get(image_url, max_bytes=20 * 1024 * 1024, allow_private=False)
        if not source.content or not source.content_type.startswith("image/"):
            raise ValueError("Expected a nonempty image at the supplied public URL")
        res = drv.edit_image(source.content, prompt, {})
    return _payload(res, "images")


def generate_video(
    model: str,
    prompt: str,
    image_url: str | None = None,
    duration: int | None = None,
    aspect_ratio: str | None = None,
) -> dict[str, Any]:
    """Generate a video from a prompt (text-to-video or image-to-video).

    Args:
        model: A ``provider/model`` string, e.g. ``"muapi/kling-video-v2-1-image-to-video"``.
        prompt: Text description / motion prompt.
        image_url: Optional start-frame image URL (makes it image-to-video).
        duration: Optional clip length in seconds.
        aspect_ratio: Optional aspect ratio such as ``"16:9"``.

    Returns:
        A dict with ``urls`` (list of video URLs), ``model``, and ``cost``.
    """
    from ..drivers.video_gen_registry import get_video_gen_driver_for_model

    drv = get_video_gen_driver_for_model(model)
    options: dict[str, Any] = {}
    if image_url:
        options["image_url"] = image_url
    if duration is not None:
        options["duration"] = duration
    if aspect_ratio:
        options["aspect_ratio"] = aspect_ratio
    res = drv.generate_video(prompt, options)
    return _payload(res, "videos")


def generate_music(model: str, prompt: str, instrumental: bool = False, duration: int | None = None) -> dict[str, Any]:
    """Generate a music track from a text prompt.

    Args:
        model: A ``provider/model`` string, e.g. ``"muapi/suno-create-music"``.
        prompt: Description of the desired music (style, mood, lyrics theme).
        instrumental: If true, generate without vocals.
        duration: Optional target length in seconds.

    Returns:
        A dict with ``urls`` (list of audio URLs), ``model``, and ``cost``.
    """
    from ..drivers.music_registry import get_music_driver_for_model

    drv = get_music_driver_for_model(model)
    options: dict[str, Any] = {"instrumental": instrumental}
    if duration is not None:
        options["duration"] = duration
    res = drv.generate_music(prompt, options)
    return _payload(res, "audio")


def resume_media_job(handle_json: str) -> dict[str, Any]:
    """Reconnect to a previously-submitted media job and return its current state.

    Args:
        handle_json: The JSON string of a ``JobHandle`` (from a prior ``poll=False`` submission).

    Returns:
        A dict with ``status``, ``done`` (bool), and ``urls`` (any produced assets).
    """
    from ..jobs import resume

    result = resume(handle_json)
    return {
        "status": result.status,
        "done": result.done,
        "urls": [a.url for a in result.assets if a.url],
    }


def list_media_models(modality: str) -> dict[str, Any]:
    """List known media models for a modality (``image`` / ``video`` / ``audio`` / ``lipsync``).

    Args:
        modality: The modality to list.

    Returns:
        A dict with ``models`` (list of ``provider/model`` ids).
    """
    from ..drivers.media_capabilities import get_models_by_modality

    return {"models": get_models_by_modality(modality)}


def transcribe_media(source: str, language: str = "", timestamps: bool = True, max_chars: int = 20000) -> str:
    """Transcribe a video, podcast or audio file (URL or local path) into timestamped text.

    Works with direct audio/video links, local files, and video/podcast pages
    such as YouTube when yt-dlp is installed. Long media is split and stitched
    automatically.

    Args:
        source: URL or local file path of the media.
        language: Optional ISO language code hint such as "en" or "es".
        timestamps: Prefix each line with its [HH:MM:SS] timestamp.
        max_chars: Maximum characters of transcript to return.

    Returns:
        The transcript as Markdown, or a line starting with "Error:".
    """
    from .understand.tools import transcribe_media as _transcribe_media

    return _transcribe_media(source, language=language, timestamps=timestamps, max_chars=max_chars)


def summarize_media(source: str, focus: str = "") -> str:
    """Summarize a video, podcast or audio file (URL or local path) with timestamped key points.

    Transcribes the media first, then summarizes the transcript.

    Args:
        source: URL or local file path of the media.
        focus: Optional topic to focus the summary on.

    Returns:
        A Markdown summary with timestamped key points, or a line starting with "Error:".
    """
    from .understand.tools import summarize_media as _summarize_media

    return _summarize_media(source, focus=focus)


_TOOL_FNS = (
    generate_image,
    edit_image,
    generate_video,
    generate_music,
    resume_media_job,
    list_media_models,
    transcribe_media,
    summarize_media,
)


def media_tool_definitions() -> list[ToolDefinition]:
    """Return one :class:`ToolDefinition` per media tool."""
    return [tool_from_function(fn) for fn in _TOOL_FNS]


def register_media_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register all media tools into *registry* and return it (for chaining)."""
    for td in media_tool_definitions():
        registry.add(td)
    return registry
