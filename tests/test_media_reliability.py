"""Agent tools exercise the actual provider adapters without paid requests."""

from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest

from prompture import estimate_media_cost, quote_media_cost
from prompture.drivers.google_img_gen_driver import GoogleImageGenDriver
from prompture.drivers.runway_img_gen_driver import RunwayImageGenDriver
from prompture.media import agent_tools, hosting

FACTORY = "prompture.drivers.img_gen_registry.get_img_gen_driver_for_model"


class TestImageTools:
    """Translate inputs to provider options and retain usable results."""

    @pytest.mark.parametrize(
        "ratio,expected,n", [("1:1", "1024:1024", 1), ("16:9", "1344:756", 2), ("9:16", "756:1344", 1)]
    )
    def test_runway(self, ratio, expected, n):
        driver = RunwayImageGenDriver(api_key="dummy", model="nano_banana_3")
        with patch(FACTORY, return_value=driver), patch("httpx.Client") as client:
            http = client.return_value.__enter__.return_value
            http.post.return_value.status_code = 200
            http.post.return_value.json.return_value = {"id": "job"}
            http.get.return_value.status_code = 200
            http.get.return_value.json.return_value = {
                "status": "SUCCEEDED",
                "output": ["https://example.com/img.png"] * n,
            }
            result = agent_tools.generate_image("runway/nano_banana_3", "draw", ratio, n)
            body = http.post.call_args.kwargs["json"]
            assert body["ratio"] == expected
            assert body["outputCount"] == n
            assert result["cost"] == estimate_media_cost("runway/nano_banana_3", n=n) == 0.04 * n

    def test_openai_options(self):
        assert agent_tools._image_options("openai/gpt-image-2.6-flare", "3:2", 2) == {"size": "1536x1024", "n": 2}

    def test_google_inline_and_edit(self, monkeypatch):
        host = hosting.InMemoryHost()
        monkeypatch.setattr(hosting, "_DEFAULT_HOST", host)
        driver = GoogleImageGenDriver(api_key="dummy", model="gemini-nano-banana-3")
        driver._client = Mock()
        generate = driver._client.models.generate_content
        part = NS(inline_data=NS(data=b"generated", mime_type="image/png"))
        generate.return_value = NS(candidates=[NS(content=NS(parts=[part]))])
        model = "google/gemini-nano-banana-3"
        with (
            patch(FACTORY, return_value=driver),
            patch.object(agent_tools, "safe_get", return_value=NS(content=b"input", content_type="image/png")),
        ):
            result = agent_tools.generate_image(model, "draw")
            assert host.get(result["urls"][0]) == b"generated"
            assert result["cost"] == quote_media_cost(model)
            edited = agent_tools.edit_image(model, "https://example.com/input.png", "edit")
            assert host.get(edited["urls"][0]) == b"generated"
            assert generate.call_args.kwargs["contents"][0].parts[0].inline_data.data == b"input"


class TestQuotes:
    """Unknown pricing stays distinguishable from zero."""

    @pytest.mark.parametrize(
        "model,params,cost",
        [
            ("runway/nano_banana_3", {}, 0.04),
            ("runway/nano_banana_3", {"ratio": "2048:2048", "n": 2}, 0.12),
            ("runway/nano_banana_3", {"output_format": "svg"}, 0.24),
            ("runway/nano_banana_3_upscale", {"resolution": "8k"}, 0.35),
            ("runway/nano_banana_3_layers", {}, 0.24),
            ("vertex_ai/gemini-nano-banana-3", {"image_size": "2K"}, 0.0504),
            ("google/gemini-nano-banana-3", {"image_size": "16K"}, None),
            ("missing/unknown", {}, None),
        ],
    )
    def test_tiers(self, model, params, cost):
        assert quote_media_cost(model, params) == cost
        assert estimate_media_cost(model, params) == (cost or 0.0)
