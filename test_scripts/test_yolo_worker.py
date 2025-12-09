import pytest
import asyncio
import json
import base64
from unittest.mock import AsyncMock, MagicMock, patch
from yolo_service.main import init_bitnet_connection, handle_image, main, images_processed, inference_time, bitnet_channel
from prometheus_client import CollectorRegistry
from contextlib import asynccontextmanager

from PIL import Image
from io import BytesIO

@asynccontextmanager
async def fake_process():
    yield



@pytest.mark.asyncio
async def test_init_bitnet_connection():
    mock_connection = AsyncMock()
    mock_channel = AsyncMock()
    mock_queue = AsyncMock()
    mock_connection.channel.return_value = mock_channel
    mock_channel.declare_queue.return_value = mock_queue

    with patch("yolo_service.main.aio_pika.connect_robust", return_value=mock_connection):
        await init_bitnet_connection()

    mock_connection.channel.assert_awaited_once()
    mock_channel.declare_queue.assert_awaited_once_with("bitnet_queue", durable=True)

@pytest.mark.asyncio
async def test_handle_image_sends_prompt():
    img = Image.new("RGB", (10, 10))
    buf = BytesIO()
    img.save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode()

    payload = {"user_id": "user1", "task_id": "task1", "image": img_b64}
    mock_message = AsyncMock()
    mock_message.body = json.dumps(payload).encode()
    mock_message.process = fake_process

    mock_exchange = AsyncMock()
    mock_channel = AsyncMock()
    mock_channel.default_exchange = mock_exchange

    with patch("yolo_service.main.bitnet_channel", mock_channel):
        fake_result = MagicMock()
        mock_cls = MagicMock()
        mock_cls.item.return_value = 0
        fake_result.boxes.cls.int.return_value = [mock_cls]
        fake_result.names = {0: "apple"}

        with patch("yolo_service.main.model", return_value=[fake_result]):
            await handle_image(mock_message)

    mock_exchange.publish.assert_awaited_once()
    msg_sent = mock_exchange.publish.call_args[0][0]
    sent_payload = json.loads(msg_sent.body.decode())
    assert sent_payload["user_id"] == "user1"
    assert "prompt" in sent_payload


@pytest.mark.asyncio
async def test_main_connects_and_consumes():
    mock_connection = AsyncMock()
    mock_channel = AsyncMock()
    mock_queue = AsyncMock()
    mock_connection.channel.return_value = mock_channel
    mock_channel.declare_queue.return_value = mock_queue
    mock_queue.consume = AsyncMock()
    mock_connection.is_closed = False

    with patch("yolo_service.main.aio_pika.connect_robust", return_value=mock_connection):
        with patch("yolo_service.main.handle_image", new_callable=AsyncMock):
            task = asyncio.create_task(main())
            await asyncio.sleep(0.01) 
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    assert mock_connection.channel.await_count == 2
    mock_channel.declare_queue.assert_awaited()
    mock_queue.consume.assert_awaited_once()

@pytest.mark.asyncio
async def test_handle_image_updates_metrics():
    registry = CollectorRegistry()
    test_counter = images_processed.__class__('worker_images_processed_total', 'Total images processed by YOLO worker', registry=registry)
    test_histogram = inference_time.__class__('yolo_worker_inference_seconds', 'Time taken for YOLO inference', registry=registry)

    img = Image.new("RGB", (10, 10))
    buf = BytesIO()
    img.save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode()

    payload = {"user_id": "user1", "task_id": "task1", "image": img_b64}
    mock_message = AsyncMock()
    mock_message.body = json.dumps(payload).encode()

    class FakeProcess:
        async def __aenter__(self): return None
        async def __aexit__(self, exc_type, exc, tb): return None

    mock_message.process = lambda: FakeProcess()

    mock_exchange = AsyncMock()
    mock_bitnet_channel = AsyncMock()
    mock_bitnet_channel.default_exchange = mock_exchange
    with patch("yolo_service.main.bitnet_channel", mock_bitnet_channel):
        fake_result = MagicMock()
        fake_cls = MagicMock()
        fake_cls.item.return_value = 0
        fake_result.boxes.cls.int.return_value = [fake_cls]
        fake_result.names = {0: "apple"}

        with patch("yolo_service.main.model", return_value=[fake_result]):
            await handle_image(mock_message)

    samples = list(images_processed.collect())[0].samples
    assert any(s.value > 0 for s in samples)

    hist_samples = list(inference_time.collect())[0].samples
    assert any(s.value > 0 for s in hist_samples if s.name.endswith("_sum"))

    mock_exchange.publish.assert_awaited_once()