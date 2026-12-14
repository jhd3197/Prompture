"""Regression coverage for the December image and Responses API migrations."""

from __future__ import annotations

import io
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from prompture.drivers import _nano_banana
from prompture.drivers._effort import google_thinking_level
from prompture.drivers._openai_responses import build_request, responses_input, result_from_response
from prompture.drivers.async_google_img_gen_driver import AsyncGoogleImageGenDriver
from prompture.drivers.google_img_gen_driver import GoogleImageGenDriver
from prompture.drivers.openai_driver import OpenAIDriver, request_api
from prompture.drivers.openai_img_gen_driver import OpenAIImageGenDriver
from prompture.drivers.stability_img_gen_driver import StabilityImageGenDriver
from prompture.infra.discovery import get_image_model_controls


def gemini_image_response():
    from google.genai import types

    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    parts=[
                        types.Part.from_bytes(data=b"<svg/>", mime_type="image/svg+xml"),
                        types.Part.from_bytes(data=b"preview", mime_type="image/png"),
                    ]
                )
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=10,
            candidates_token_count=20,
            thoughts_token_count=3,
            candidates_tokens_details=[types.ModalityTokenCount(modality="IMAGE", token_count=18)],
        ),
    )


class TestNanoBanana:
    def test_generate_preserves_parts_and_usage(self):
        pytest.importorskip("google.genai")
        driver = GoogleImageGenDriver()
        driver._client = Mock()
        driver._client.models.generate_content.return_value = gemini_image_response()
        out = driver.generate_image("a map", {"image_size": "8K"})
        kwargs = driver._client.models.generate_content.call_args.kwargs
        assert kwargs["model"] == _nano_banana.MODEL
        assert kwargs["config"].image_config.aspect_ratio is None
        assert kwargs["config"].image_config.image_size == "8K"
        assert [image.media_type for image in out["images"]] == ["image/svg+xml", "image/png"]
        assert out["meta"]["cost"] == pytest.approx(0.000593, abs=0.000001)
        assert get_image_model_controls("google/" + driver.model)["max_n"] == 1

    async def test_async_uses_aio_and_rejects_empty_result(self):
        pytest.importorskip("google.genai")
        driver = AsyncGoogleImageGenDriver()
        driver._client = Mock()
        driver._client.aio.models.generate_content = AsyncMock(return_value=NS(candidates=[]))
        with pytest.raises(ValueError, match="no output image"):
            await driver.generate_image("draw", {})
        driver._client.aio.models.generate_content.assert_awaited_once()

    def test_sdk_mask_convention(self):
        types = pytest.importorskip("google.genai.types")
        if "image_metadata" not in types.Part.model_fields:
            with pytest.raises(RuntimeError, match="3.8.0"):
                _nano_banana.request("draw", {"background": "transparent"})
            return
        from PIL import Image

        picture = Image.new("RGBA", (2, 1), (0, 0, 0, 255))
        picture.putpixel((1, 0), (0, 0, 0, 0))
        src = io.BytesIO()
        picture.save(src, format="PNG")
        req = _nano_banana.request("edit", {"background": "transparent"}, src.getvalue(), src.getvalue())
        base, mask, _ = req["contents"][0].parts
        assert base.image_metadata.reference_type == "BASE_IMAGE"
        assert mask.image_metadata.reference_type == "MASK"
        with Image.open(io.BytesIO(mask.inline_data.data)) as binary:
            assert [binary.getpixel((i, 0)) for i in range(2)] == [0, 255]


class TestDriverMigrations:
    def test_stability_keys_stay_with_their_service(self, monkeypatch):
        monkeypatch.setenv("STABILITY_API_KEY", "old")
        monkeypatch.delenv("STABILITY_ENDPOINT", raising=False)
        monkeypatch.delenv("COMFY_API_KEY", raising=False)
        assert StabilityImageGenDriver().api_key is None
        monkeypatch.setenv("COMFY_API_KEY", "new")
        assert StabilityImageGenDriver().api_key == "new"
        assert StabilityImageGenDriver(endpoint="https://proxy.example").api_key == "old"

    def test_google_carbon_and_openai_default_routing(self):
        assert google_thinking_level("medium", "models/gemini-4-carbon") == "medium"
        driver = NS(model="gpt-4o-mini", api="chat_completions")
        opts = {"model": "gpt-6.2-sol"}
        assert request_api(driver, opts, tools=True) == "responses"
        driver._explicit_api = "chat_completions"
        with pytest.raises(ValueError, match="requires the Responses"):
            request_api(driver, opts, tools=True)

    def test_format_prefix_and_hosted_tools(self):
        driver = NS(model="gpt-6.3-astra")
        req = build_request(
            driver,
            [{"role": "system", "content": "Extract"}],
            {"json_mode": True, "text": {"verbosity": "low"}, "instructions": "Use UTC"},
            [{"type": "video_read"}],
        )
        assert req["text"] == {"verbosity": "low", "format": {"type": "json_object"}}
        assert req["input"][0]["role"] == "developer"
        assert req["instructions"] == "Use UTC"
        assert req["tools"] == [{"type": "video_read", "execution": "server"}]

    @pytest.mark.parametrize(
        "options",
        [{"effort": "none"}, {"service_tier": "flex"}, {"service_tier": "ultrafast"}, {"reasoning": {"mode": "pro"}}],
    )
    def test_invalid_63_options(self, options):
        with pytest.raises(ValueError):
            build_request(NS(model="gpt-6.3-astra"), [], options)

    def test_background_and_opaque_replay(self):
        driver = NS(model="gpt-6.2-sol")
        options = {"background": True, "background_options": {"completion_window": "2h"}}
        assert build_request(driver, [], options)["store"] is True
        pending = result_from_response(driver, {"id": "resp_1", "status": "queued"}, driver.model, options)
        assert pending["meta"]["response_id"] == "resp_1"
        opaque = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque"}
        assert responses_input([{"role": "assistant", "content": "ok", "_openai_reasoning": [opaque]}])[0] == opaque

    def test_image_generation_format_and_cost(self):
        driver = object.__new__(OpenAIImageGenDriver)
        driver.model = "gpt-image-2.6-flare"
        driver.client = Mock()
        driver.client.images.generate.return_value = NS(
            data=[NS(b64_json="eA==", revised_prompt=None)],
            output_format="svg",
            usage=NS(input_tokens_details=NS(text_tokens=10, image_tokens=0), output_tokens=100),
        )
        result = driver.generate_image("a map", {"complexity": "low", "output_format": "svg"})
        assert driver.client.images.generate.call_args.kwargs["complexity"] == "low"
        assert result["images"][0].media_type == "image/svg+xml"
        assert result["meta"]["cost"] == 0.00305

    def test_long_context_and_cache_writes(self, monkeypatch):
        from prompture.drivers._usage_reporting import usage_meta
        from prompture.infra import model_rates

        monkeypatch.setattr(
            model_rates, "get_model_rates", lambda *a: {"input": 2, "output": 10, "cache_read": 0.1, "cache_write": 2.5}
        )
        driver = object.__new__(OpenAIDriver)
        for prompt, factor in ((272000, 1), (272001, 2)):
            meta = usage_meta(
                driver,
                "openai",
                "gpt-6.2-sol",
                {
                    "input_tokens": prompt,
                    "output_tokens": 10,
                    "input_tokens_details": {
                        "cache_write_tokens": 200,
                        "cache_write_tokens_details": {"ttl_30m_tokens": 120, "ttl_12h_tokens": 80},
                    },
                },
                responses_api=True,
            )
            assert meta["cost_breakdown"]["cache_write_30m"] == pytest.approx(120 * 2.5 * factor / 1e6)
            assert meta["cost_breakdown"]["cache_write_12h"] == pytest.approx(80 * 5 * factor / 1e6)


def test_hosted_nano_edit_and_resolution_billing():
    from prompture.drivers.muapi_aggregator_driver import MuapiImageGenDriver
    from prompture.drivers.runway_img_gen_driver import RunwayImageGenDriver
    from prompture.infra.media_pricing import estimate_media_cost

    driver = MuapiImageGenDriver(api_key="test", model="nano-banana-3")
    driver.upload_file = Mock(side_effect=["a", "b"])
    driver._run_image = Mock()
    driver.edit_image([b"a", b"b"], "combine", {"resolution": "8K", "enable_web_search": True})
    slug, payload, _ = driver._run_image.call_args.args
    assert slug == "nano-banana-3-edit"
    assert payload["images_list"] == ["a", "b"]
    assert estimate_media_cost("muapi/" + slug, payload) == pytest.approx(0.3816)
    runway = RunwayImageGenDriver(api_key="test", model="nano_banana_3")
    assert runway._build_body("draw", {"ratio": "1344:756", "n": 4})[1]["outputCount"] == 4
    with pytest.raises(ValueError, match="pixel dimensions"):
        runway._build_body("draw", {"ratio": "16:9"})


async def test_async_vertex_generation():
    from prompture.drivers.vertex_img_gen_driver import AsyncVertexImageGenDriver

    pytest.importorskip("google.genai")
    driver = AsyncVertexImageGenDriver(api_key="test", location="global")
    client = Mock()
    client.aio.models.generate_content = AsyncMock(return_value=gemini_image_response())
    driver._vertex._client = client
    out = await driver.generate_image("draw a map", {})
    assert out["meta"]["model_name"] == "vertex_ai/gemini-nano-banana-3"
    assert len(out["images"]) == 2


def test_new_openai_sdk_serializes_responses_request():
    import json

    openai = pytest.importorskip("openai", minversion="3.67.0")
    import httpx2

    captured = {}

    def handle(request):
        captured.update(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "resp_1",
                "object": "response",
                "status": "completed",
                "model": "gpt-6.3-astra",
                "output": [],
                "usage": {"input_tokens": 12, "output_tokens": 0, "total_tokens": 12},
            },
        )

    with openai.OpenAI(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handle))) as client:
        driver = object.__new__(OpenAIDriver)
        driver.model, driver.client = "gpt-6.3-astra", client
        result = driver.generate_messages_with_tools(
            [{"role": "user", "content": "what time is it?"}],
            [{"type": "clock"}],
            {"reasoning": {"experimental": {"persistent": {"deadline": "24h"}}}},
        )
    assert captured["tools"] == [{"type": "clock"}]
    assert "reasoning.encrypted_content" in captured["include"]
    assert result["meta"]["response_id"] == "resp_1"


def test_provider_only_vertex_factory_selects_global(monkeypatch):
    from prompture.drivers import get_img_gen_driver_for_model
    from prompture.infra.settings import settings

    monkeypatch.setattr(settings, "google_vertex_location", None)
    monkeypatch.delenv("GOOGLE_VERTEX_LOCATION", raising=False)
    driver = get_img_gen_driver_for_model("vertex_ai")
    assert driver.model == _nano_banana.MODEL
    assert driver.location == "global"


def test_native_audio_and_hosted_video_request():
    from prompture.media.audio import AudioContent

    content = [
        {"type": "audio", "source": AudioContent(data="YWJj", media_type="audio/wav")},
        {"type": "input_video_reference", "execution": "server", "file_id": "file_video"},
    ]
    out = build_request(NS(model="gpt-6.3-astra"), [{"role": "user", "content": content}], {}, [{"type": "video_read"}])
    assert out["input"][0]["content"] == [
        {"type": "input_audio", "audio_url": "data:audio/wav;base64,YWJj"},
        content[1],
    ]
    assert out["tools"] == [{"type": "video_read", "execution": "server"}]


def test_argon_bills_model_returned_by_provider():
    from prompture.drivers.google_driver import GoogleDriver

    driver = object.__new__(GoogleDriver)
    driver.model = "gemini-4-argon"
    driver._calculate_cost = Mock(return_value=0.123)
    result = driver._extract_usage_metadata(NS(model_version="gemini-4-carbon", text="answer"), [])
    assert result["requested_model"] == "gemini-4-argon"
    assert result["returned_model"] == "gemini-4-carbon"
    assert driver._calculate_cost.call_args.args[:2] == ("google", "gemini-4-carbon")


def test_fal_edit_uses_base_queue_and_reported_cost(monkeypatch):
    from prompture.drivers import fal_img_gen_driver as fal

    client = Mock()
    context = MagicMock()
    context.__enter__.return_value = client
    monkeypatch.setattr(fal.httpx, "Client", lambda **kw: context)
    client.post.return_value = NS(status_code=200, json=lambda: {"request_id": "abc"})
    client.get.side_effect = [
        NS(status_code=200, json=lambda: {"status": "COMPLETED"}),
        NS(
            status_code=200,
            json=lambda: {"images": [{"url": "https://assets.example/edited.png"}], "usage": {"cost": 0.042}},
        ),
    ]
    driver = fal.FalImageGenDriver(api_key="test", model="google/nano-banana-3")
    out = driver.edit_image(b"reference", "change color", {})
    assert client.post.call_args.args[0].endswith("/google/nano-banana-3/edit")
    assert client.post.call_args.kwargs["json"]["image_urls"][0].startswith("data:image/png;base64,")
    assert client.get.call_args_list[0].args[0].endswith("/google/nano-banana-3/requests/abc/status")
    assert out["meta"]["cost"] == 0.042
