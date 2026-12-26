"""Keep packaged quickstart examples executable and scheduled rate checks meaningful."""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from prompture import drivers
from prompture.extraction import core, fields
from prompture.media.image import image_from_bytes
from scripts import check_pricing_freshness as freshness


class TestQuickstart:
    """Run the packaged examples in page order with deterministic provider replies."""

    def test_examples(self, monkeypatch):
        monkeypatch.setattr(fields, "_global_registry", fields.get_registry_snapshot())
        page = Path(core.__file__).parents[1] / "pages" / "03-quickstart.md"
        examples = re.findall(r"```python\n(.*?)```", page.read_text(encoding="utf-8"), re.S)
        assert len(examples) == 5
        sarah = {"name": "Sarah Johnson", "age": 32, "occupation": "software engineer"}
        responses = [
            sarah,
            {"name": "Alice Smith", "age": 45, "occupation": "cardiologist", "email": "alice@hospital.com"},
            {"name": "Michael Chen", "skills": ["Python", "SQL"], "occupation": "data scientist"},
            sarah,
        ]
        generate = Mock(side_effect=[{"text": json.dumps(row), "meta": {}} for row in responses])
        driver = SimpleNamespace(
            model="example", supports_tool_use=False, supports_json_mode=False, generate_with_hooks=generate
        )
        monkeypatch.setattr(core, "get_driver_for_model", lambda *a, **kw: driver)
        images = Mock()
        images.generate_image.return_value = {"images": [image_from_bytes(b"source")]}
        images.edit_image.return_value = {"images": [image_from_bytes(b"edited")]}
        monkeypatch.setattr(drivers, "get_img_gen_driver_for_model", lambda model: images)
        scope = {}
        for idx, example in enumerate(examples):
            exec(compile(example, str(page), "exec", dont_inherit=True), scope)
            if idx in (0, 4):
                assert scope["result"]["json_object"] == sarah
            elif idx == 1:
                assert images.edit_image.call_args.args[0] == b"source"
            elif idx == 2:
                assert scope["person"].age == 45
            elif idx == 3:
                assert scope["professional"].skills == ["Python", "SQL"]


class TestPricingFreshness:
    """Price drift blocks the scheduled check without requiring full model catalog parity."""

    @pytest.mark.parametrize("key", ["input", "output", "cache_read", "cache_write"])
    def test_price_drift(self, key):
        assert freshness._compare_model("test", "model", {"cost": {key: 0}}, {"cost": {key: 1}})
        assert not freshness._compare_model("test", "model", {"cost": {key: 2}}, {"cost": {key: "2.0"}})

    def test_scheduled_price(self):
        active = {"input": 2, "output": 10}
        future = {"input": 4, "output": 20}
        local = {
            "cost": {"input": 1, "output": 5},
            "cost_schedule": [
                {"cost": active, "effective_date": "2000-01-01"},
                {"cost": future, "effective_date": "2999-01-01"},
            ],
        }
        for price in (active, future):
            assert not freshness._compare_model("example", "m", local, {"cost": price})
        assert freshness._compare_model("example", "m", local, {"cost": {"input": 4, "output": 10}})

    def test_price_only_gate(self, monkeypatch, tmp_path):
        monkeypatch.setattr(freshness, "RATES_DIR", tmp_path)
        (tmp_path / "example.json").write_text('{"m":{"cost":{"input":1}}}', encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["check", "--strict-prices"])
        monkeypatch.setattr(freshness, "_fetch_from_api", lambda: None)
        assert freshness.main() == 1
        data = {"example": {"models": {"m": {"cost": {"input": 2}}, "extra": {}}}}
        monkeypatch.setattr(freshness, "_fetch_from_api", lambda: data)
        assert freshness.main() == 1
        data["example"]["models"]["m"]["cost"]["input"] = 1
        assert freshness.main() == 0
