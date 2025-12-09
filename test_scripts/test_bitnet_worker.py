import pytest
import pytest_asyncio
import asyncio
import json
import time
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch
from prometheus_client import CollectorRegistry
from bitnet_service.main import ask_llm, get_health, consume_queue, prompts_processed, inference_time, rabbitmq_connected, RABBITMQ_URL
import httpx

@pytest.mark.asyncio
async def test_ask_llm_updates_metrics():
    prompt_text = "Test prompt"

    registry = CollectorRegistry()
    test_counter = prompts_processed.__class__('worker_prompts_processed_total', 'Total prompts processed by BitNet worker', registry=registry)
    test_histogram = inference_time.__class__('bitnet_worker_inference_seconds', 'Time taken for BitNet inference', registry=registry)

    async def fake_post(self, url, json, timeout):
        class FakeResponse:
            def raise_for_status(self): return None
            def json(self): return {"content": "Fake response"}
        return FakeResponse()

    with patch("httpx.AsyncClient.post", new=fake_post):
        content = await ask_llm(prompt_text, n_predict=10)
        assert content == "Fake response"


    assert content == "Fake response"
    counter_samples = list(prompts_processed.collect())[0].samples
    assert any(s.value > 0 for s in counter_samples)
    hist_samples = list(inference_time.collect())[0].samples
    assert any(s.value > 0 for s in hist_samples if s.name.endswith("_sum"))


@pytest.mark.asyncio
async def test_get_health():
    async def fake_get(self, url, timeout):
        class FakeResponse:
            status_code = 200
            def json(self): return {"status": "ok"}
        return FakeResponse()

    with patch("httpx.AsyncClient.get", new=fake_get):
        result = await get_health()
        assert result is True


@pytest.mark.asyncio
async def test_consume_queue():
    mock_connection = AsyncMock()
    mock_channel = AsyncMock()
    mock_queue = AsyncMock()
    mock_exchange = AsyncMock()
    mock_channel.default_exchange = mock_exchange
    mock_queue.consume = AsyncMock()
    mock_channel.declare_queu
