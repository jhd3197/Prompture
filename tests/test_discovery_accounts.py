"""Model availability is scoped to the effective provider configuration."""

from unittest.mock import Mock

import pytest

from prompture.infra import discovery
from prompture.infra.provider_env import ProviderEnvironment


class TestAccountDiscovery:
    """Distinct credentials and endpoints must not share catalog entries."""

    @pytest.mark.parametrize("attr", ["openai_api_key", "ollama_endpoint"])
    def test_isolation(self, monkeypatch, attr):
        monkeypatch.setattr(discovery, "_discovery_cache", discovery.MemoryCacheBackend())
        driver = Mock()
        driver.list_models.side_effect = [["first"], ["second"]]
        monkeypatch.setattr(discovery, "_get_driver_class", lambda name: driver)
        monkeypatch.setattr(discovery, "_is_provider_configured", lambda provider, env: provider == "openai")
        for suffix, expected in [("A", "first"), ("B", "second"), ("A", "first"), ("B", "second")]:
            env = ProviderEnvironment(**{attr: "synthetic-" + suffix})
            assert discovery.get_available_models(env=env) == ["openai/" + expected]
        assert driver.list_models.call_count == 2
        assert all("synthetic" not in key for key in discovery._discovery_cache._data)

    def test_image_overrides(self, monkeypatch):
        monkeypatch.setattr(discovery, "get_available_models", lambda **kwargs: [])
        env = ProviderEnvironment(google_vertex_project_id="test", comfy_api_key="test", runway_api_key="test")
        models = discovery.get_available_image_gen_models(env=env)
        assert "runway/nano_banana_3" in models
        assert "vertex_ai/gemini-nano-banana-3" in models
        assert any(name.startswith("stability/") for name in models)
