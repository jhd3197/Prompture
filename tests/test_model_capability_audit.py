"""Regression coverage for provider limits, live metadata and request parameters."""

from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from prompture.drivers._openai_chat import build_chat_request
from prompture.drivers._openai_responses import build_request
from prompture.drivers.openai_driver import _apply_openai_reporting_options
from prompture.drivers.openrouter_driver import OpenRouterDriver
from prompture.infra import model_rates as rates
from prompture.infra.capabilities import get_capabilities


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Never consult a user's cache or the network."""
    monkeypatch.setattr(rates, "_loaded", True)
    monkeypatch.setattr(rates, "_data", None)


class TestBundledCapabilities:
    """Check limits and feature flags independently of models.dev."""

    @pytest.mark.parametrize(
        "provider, model, context, output",
        [
            ("claude", "claude-sonnet-4-6", None, 128000),
            ("claude", "claude-haiku-4-5", None, 64000),
            ("azure", "claude-sonnet-4-6", 1000000, 128000),
            ("azure", "gpt-4.1", 1047576, None),
            ("azure", "gpt-5-mini", 400000, 128000),
            *((p, m, 400000, 128000) for p in ("azure", "openai") for m in ("gpt-5.1", "gpt-5.2")),
            *(("bedrock", f"amazon.nova-{m}-v1:0", None, 10000) for m in ("pro", "lite", "micro")),
            ("cohere", "command-a-03-2025", None, 8000),
            *(
                ("cohere", m, None, 4000)
                for m in ("command-r-08-2024", "command-r-plus-08-2024", "command-r7b-12-2024")
            ),
            *((p, f"gemini-2.5-{m}", 1048576, None) for p in ("google", "google_vertexai") for m in ("pro", "flash")),
            ("mistral", "mistral-large-latest", 1048576, None),
            ("mistral", "mistral-medium-latest", 262144, None),
            ("mistral", "mistral-small-latest", 262144, None),
            ("mistral", "ministral-8b-latest", 262144, None),
            ("grok", "grok-4.20-0309-reasoning", 1000000, None),
            ("grok", "grok-4.20-0309-non-reasoning", 1000000, None),
            ("grok", "grok-4.20-multi-agent-0309", 1000000, None),
        ],
    )
    def test_limits(self, provider, model, context, output):
        caps = rates.get_model_capabilities(provider, model)
        assert caps is not None
        if context is not None:
            assert caps.context_window == context
        if output is not None:
            assert caps.max_output_tokens == output

    @pytest.mark.parametrize(
        "provider, model",
        [
            ("anthropic", "claude-haiku-4-5"),
            *((p, f"gpt-5.{v}") for p in ("azure", "openai") for v in (1, 2, 4)),
            ("openrouter", "openai/gpt-5.4"),
            *(("mistral", f"mistral-{m}-latest") for m in ("large", "medium", "small")),
        ],
    )
    def test_reasoning(self, provider, model):
        assert rates.get_model_capabilities(provider, model).is_reasoning is True

    @pytest.mark.parametrize(
        "provider, model",
        [
            ("azure", "gpt-5.1"),
            ("azure", "gpt-5.2"),
            ("moonshot", "kimi-k2.6"),
            ("openai", "gpt-5.5"),
            ("openai", "gpt-6-luna"),
        ],
    )
    def test_omit_temperature(self, provider, model):
        with patch.object(rates, "_lookup_model", return_value={"temperature": True}):
            assert rates.get_model_capabilities(provider, model).supports_temperature is False


class TestLiveMetadata:
    """Preserve driver-specific limits without discarding unrelated live fields."""

    @pytest.mark.parametrize("provider", ["google", "google_vertexai", "vertexai"])
    @pytest.mark.parametrize("model", ["gemini-4-carbon", "gemini-4-argon"])
    def test_segment_is_not_long_decode_limit(self, provider, model):
        live = {"limit": {"output": 32768}, "temperature": True}
        with patch.object(rates, "_lookup_model", return_value=live):
            caps = rates.get_model_capabilities(provider, model)
        assert caps.max_output_tokens == 1048576
        assert caps.supports_temperature is False

    @pytest.mark.parametrize("size", ["8b", "70b"])
    def test_bedrock_invoke_model(self, size):
        model = f"meta.llama3-1-{size}-instruct-v1:0"
        assert model in rates.get_kb_models_for_provider("bedrock")
        live = {"limit": {"output": 4096, "context": 123456}, "tool_call": True}
        with patch.object(rates, "_lookup_model", return_value=live):
            caps = rates.get_model_capabilities("bedrock", model)
        assert caps.max_output_tokens == 2048
        assert caps.supports_tool_use is False
        assert caps.context_window == 123456

    @pytest.mark.parametrize("model", ["grok/grok-4.20-multi-agent-0309", "bedrock/meta.llama3-1-8b-instruct-v1:0"])
    def test_provider_tool_support_does_not_imply_client_tools(self, model):
        driver = SimpleNamespace(supports_tool_use=True)
        assert get_capabilities(model, driver=driver).tool_use is False
        assert get_capabilities(model).tool_use is False
        assert get_capabilities("grok/grok-4.20-0309-reasoning", driver=driver).tool_use is True

    def test_discovery_only_serializes_capabilities(self):
        caps = rates.get_model_capabilities("google", "gemini-4-carbon")
        assert not any("prefer_local" in key for key in asdict(caps))

    def test_codestral_context_is_independent_of_output(self):
        with patch.object(rates, "_lookup_model", return_value={"limit": {"context": 256000, "output": 4096}}):
            caps = rates.get_model_capabilities("mistral", "codestral-latest")
        assert caps.context_window == 131072
        assert caps.max_output_tokens == 4096

    def test_sparse_live_record(self):
        with patch.object(rates, "_lookup_model", return_value={"limit": {"context": 123456}, "tool_call": False}):
            caps = rates.get_model_capabilities("openai", "gpt-5.2")
        assert caps.context_window == 123456
        assert caps.supports_tool_use is False
        assert caps.is_reasoning is True
        assert caps.max_output_tokens == 128000


class TestReasoningTemperature:
    """Temperature is conditional on the resolved GPT effort."""

    @pytest.mark.parametrize("effort, allowed", [(None, True), ("none", True), ("high", False)])
    def test_openrouter_chat_and_tools(self, effort, allowed):
        driver = OpenRouterDriver(api_key="test", model="openai/gpt-5.4")
        opts = {"temperature": 0.3, "effort": effort}
        messages = [{"role": "user", "content": "Hi"}]
        with patch("prompture.drivers.openrouter_driver.requests.post") as post:
            post.return_value.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
            driver._do_generate(messages, opts)
        tool_request = build_chat_request(driver, messages, [], opts, driver.chat_profile, stream=True)
        for payload in (post.call_args.kwargs["json"], tool_request.payload):
            assert ("temperature" in payload) is allowed
            if effort:
                assert payload["reasoning"]["effort"] == effort

    @pytest.mark.parametrize("model", ["gpt-5.1", "gpt-5.2", "gpt-5.4"])
    def test_explicit_effort_takes_precedence(self, model):
        kwargs = {"model": model, "temperature": 0.2}
        _apply_openai_reporting_options(kwargs, {"effort": "none", "reasoning_effort": "high"})
        assert "temperature" not in kwargs
        driver = SimpleNamespace(model=model, _get_model_config=lambda *_: {"supports_temperature": True})
        opts = {"effort": "high", "reasoning": {"effort": "none"}, "temperature": 0.2}
        assert build_request(driver, [], opts)["temperature"] == 0.2
        del opts["reasoning"]
        assert "temperature" not in build_request(driver, [], opts)
