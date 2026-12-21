"""A queued Responses job has one submission and one billable outcome."""

from unittest.mock import AsyncMock, Mock

import pytest

from prompture.drivers.async_openai_driver import AsyncOpenAIDriver
from prompture.drivers.openai_driver import OpenAIDriver
from prompture.exceptions import DriverError, ExtractionError
from prompture.extraction import async_core, core

MODEL = "gpt-6.3-astra"
PENDING = {"id": "resp_job", "status": "queued", "model": MODEL}
DONE = {**PENDING, "status": "completed", "output": [], "usage": {"input_tokens": 100, "output_tokens": 20}}
OPTIONS = {"background": True, "background_options": {"completion_window": "2h"}}


def make_driver(cls=OpenAIDriver):
    driver = cls(api_key="dummy", model=MODEL)
    driver.client = Mock()
    driver._auto_record_usage = Mock()
    return driver


class TestBackgroundUsage:
    """Only a terminal result is counted, including when polled more than once."""

    def test_immediate_extraction(self):
        driver = make_driver()
        with pytest.raises(ValueError, match="retrieve_response"):
            core.ask_for_json(driver, "who", {}, options=OPTIONS)
        driver.client.responses.create.assert_not_called()
        driver.client.responses.create.return_value = PENDING
        with pytest.raises(ExtractionError, match="resp_job"):
            core.ask_for_json(driver, "who", {}, strategy="provider_native", cache=False)
        driver.client.responses.create.assert_called_once()

    def test_pending_and_completed(self):
        driver = make_driver()
        driver.client.responses.create.return_value = PENDING
        driver.client.responses.retrieve.side_effect = [{**PENDING, "status": "in_progress"}, DONE, DONE]
        result = driver.generate_with_hooks("who", OPTIONS)
        job = result["meta"]["response_id"]
        assert driver.retrieve_response(job)["stop_reason"] == "pending"
        driver._auto_record_usage.assert_not_called()
        first = driver.retrieve_response(job)
        second = driver.retrieve_response(job)
        driver._auto_record_usage.assert_called_once()
        assert driver._auto_record_usage.call_args.args[0]["meta"]["total_tokens"] == 120
        assert first["meta"]["cost"] == second["meta"]["cost"] == pytest.approx(0.0016 * 0.7)

    async def test_async(self):
        driver = make_driver(AsyncOpenAIDriver)
        driver.client.responses.create = AsyncMock(return_value=PENDING)
        with pytest.raises(ValueError, match="retrieve_response"):
            await async_core.ask_for_json(driver, "who", {}, options=OPTIONS)
        driver.client.responses.create.assert_not_awaited()
        driver.client.responses.retrieve = AsyncMock(side_effect=[PENDING, DONE, DONE])
        await driver.generate_with_hooks("who", OPTIONS)
        for _ in range(3):
            await driver.retrieve_response("resp_job")
        driver._auto_record_usage.assert_called_once()

    @pytest.mark.parametrize("status", ["failed", "cancelled"])
    def test_unsuccessful(self, status):
        driver = make_driver()
        driver.client.responses.retrieve.return_value = {**PENDING, "status": status}
        with pytest.raises(DriverError, match=status):
            driver.retrieve_response("resp_job")
        driver._auto_record_usage.assert_not_called()
