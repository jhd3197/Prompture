"""Regression tests for cache identity, validation and immediate extraction."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel

from prompture.exceptions import ExtractionError
from prompture.extraction import async_core, core
from prompture.infra import cache

SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}


class Person(BaseModel):
    name: str


def reply(name):
    return {"text": json.dumps({"name": name}), "meta": {"cost": 0.01, "total_tokens": 2}}


def stub(responses, asynchronous=False):
    fn = (AsyncMock if asynchronous else Mock)(side_effect=responses)
    return SimpleNamespace(
        model="test",
        supports_tool_use=False,
        supports_json_mode=False,
        generate_with_hooks=fn,
        generate_messages_with_hooks=fn,
    )


@pytest.fixture(autouse=True)
def memory_cache(monkeypatch):
    monkeypatch.setattr(cache, "_cache_instance", None)
    cache.configure_cache(backend="memory", enabled=True)


class TestExtractionCache:
    """Cache entries belong to one effective request and cannot be mutated by callers."""

    @pytest.mark.parametrize(
        "first,second",
        [
            ({"system_prompt": "one"}, {"system_prompt": "two"}),
            ({"images": [b"first"]}, {"images": [b"second"]}),
            ({"options": {"model": "a"}}, {"options": {"model": "b"}}),
            ({"options": {"previous_response_id": "a"}}, {"options": {"previous_response_id": "b"}}),
        ],
    )
    def test_identity_and_mutation(self, first, second):
        driver = stub([reply("A"), reply("B")])
        a = core.ask_for_json(driver, "who", SCHEMA, **first)
        a["json_object"]["name"] = "mutated"
        for _ in range(2):
            hit = core.ask_for_json(driver, "who", SCHEMA, **first)
            assert hit["json_object"]["name"] == "A"
            assert hit["usage"]["cache_hit"] and hit["usage"]["cost"] == 0
            hit["json_object"]["name"] = "mutated"
        assert core.ask_for_json(driver, "who", SCHEMA, **second)["json_object"]["name"] == "B"

    @pytest.mark.parametrize("enabled", [True, False])
    def test_model_cache_and_override(self, monkeypatch, enabled):
        driver = stub([reply("A"), reply("B")])
        monkeypatch.setattr(core, "get_driver_for_model", lambda *a, **kw: driver)

        def ask(system):
            return core.extract_with_model(Person, "who", "openai/test", system_prompt=system, cache=enabled)[
                "model"
            ].name

        assert ask("one") == "A"
        if enabled:
            assert ask("one") == "A"
        assert ask("two" if enabled else "one") == "B"

    def test_few_shot_selection_changes_the_key(self, monkeypatch):
        from prompture.extraction.few_shot import Example

        driver = stub([reply("A"), reply("B")])
        monkeypatch.setattr(core, "get_driver_for_model", lambda *a, **kw: driver)
        examples = Mock()
        for name in ("A", "B", "B"):
            examples.select.return_value = [Example("sample", {"name": name})]
            result = core.extract_with_model(Person, "who", "openai/test", examples_store=examples)
            assert result["model"].name == name
        assert driver.generate_with_hooks.call_count == 2

    async def test_async_identity_and_override(self, monkeypatch):
        driver = stub([reply(n) for n in "ABCD"], True)
        monkeypatch.setattr(async_core, "get_async_driver_for_model", lambda *a, **kw: driver)
        for name in "AB":
            result = await async_core.ask_for_json(driver, "who", SCHEMA, system_prompt=name)
            assert result["json_object"]["name"] == name
        for name in "CD":
            result = await async_core.extract_with_model(Person, "who", "openai/test", cache=False)
            assert result["model"].name == name


class TestSchema:
    """Only valid replies are returned or cached."""

    def test_repair_and_cache(self):
        driver = stub([reply(42), reply("Alice")])
        result = core.ask_for_json(driver, "who", SCHEMA)
        assert result["json_object"]["name"] == "Alice"
        assert result["usage"]["cost"] == 0.02
        assert core.ask_for_json(driver, "who", SCHEMA)["usage"]["cache_hit"]

    def test_raw_validation(self):
        driver = stub([reply(42)])
        with pytest.raises(ExtractionError, match="Schema mismatch"):
            core.extract_and_jsonify("who", SCHEMA, driver=driver, ai_cleanup=False)

    async def test_failed_repair(self):
        driver = stub([{"text": "{}"}, reply(42), reply("valid")], True)
        with pytest.raises(ExtractionError, match="Schema mismatch"):
            await async_core.ask_for_json(driver, "who", SCHEMA)
        assert (await async_core.ask_for_json(driver, "who", SCHEMA))["json_object"]["name"] == "valid"

    def test_nested_value_is_checked_after_repair(self):
        schema = {"type": "object", "properties": {"person": SCHEMA}, "required": ["person"]}
        driver = stub([{"text": "{}"}, {"text": '{"person":{"name":42}}'}])
        with pytest.raises(ExtractionError, match=r"person\.name"):
            core.ask_for_json(driver, "who", schema)

    def test_tool_arguments(self):
        driver = stub([])
        driver.supports_tool_use = True
        driver.generate_messages_with_tools_with_hooks = Mock(
            return_value={"tool_calls": [{"name": "extract_data", "arguments": {"name": 42}}], "meta": {}}
        )
        with pytest.raises(ExtractionError, match="Schema mismatch"):
            core.ask_for_json(driver, "who", SCHEMA, strategy="tool_call")
