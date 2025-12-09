import asyncio
import aio_pika
import io
from PIL import Image
from ultralytics import YOLO
import json
import base64
from prometheus_client import Counter , Histogram , Gauge, start_http_server
import time
from aiormq.exceptions import AMQPConnectionError

images_processed = Counter('worker_images_processed_total', 'Total images processed by YOLO worker')
inference_time = Histogram('yolo_worker_inference_seconds', 'Time taken for YOLO inference')
rabbitmq_connected = Gauge('yolo_worker_rabbitmq_connected', 'RabbitMQ connection status (1 = connected, 0 = disconnected)')
RABBITMQ_URL = "amqp://user:password@rabbitmq:5672/"

model = YOLO("yolo11n.pt")

bitnet_connection = None
bitnet_channel = None
bitnet_queue = None
start_http_server (8003)


async def init_bitnet_connection():
    global bitnet_connection, bitnet_channel, bitnet_queue
    connection_attempts = 0

    while True and connection_attempts < 10:
        try:
            bitnet_connection = await aio_pika.connect_robust(RABBITMQ_URL)
            break
        except AMQPConnectionError as e:
            print(f"Connection failed: {e}")
            connection_attempts += 1
            await asyncio.sleep(3)

    bitnet_connection = await aio_pika.connect_robust(RABBITMQ_URL)
    bitnet_channel = await bitnet_connection.channel()
    bitnet_queue = await bitnet_channel.declare_queue("bitnet_queue", durable=True)
    print("bitnet publisher initialized")


async def handle_image(message: aio_pika.IncomingMessage):
    async with message.process():
        data = json.loads(message.body)
        user_id = data["user_id"]
        task_id = data["task_id"]
        image_b64 = data["image"]

        img_bytes = base64.b64decode(image_b64)
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        start_time = time.time()
        results = model(image)
        inference_time.observe(time.time()-start_time)
        images_processed.inc()

        names = []
        for result in results:
            for cls in result.boxes.cls.int():
                names.append(result.names[cls.item()])
        names_str = ", ".join(names)
        prompt = f"Make a recipe with these ingredients: {names_str}"
        print("Generated Prompt:", prompt)

        payload = {
            "task_id": task_id,
            "user_id": user_id,
            "prompt": prompt
        }
        msg = aio_pika.Message(
            body=json.dumps(payload).encode(),
            delivery_mode=aio_pika.DeliveryMode.PERSISTENT
        )

        await bitnet_channel.default_exchange.publish(
            msg,
            routing_key="bitnet_queue"  
        )
        print("Prompt sent to bitnet_queue")


async def main():
    await init_bitnet_connection()
    while True:
        try:
            connection = await aio_pika.connect_robust(RABBITMQ_URL)
            print("Yolo connected to RabbitMQ for images")
            break
        except Exception:
            print("Waiting for RabbitMQ")
            await asyncio.sleep(2)
    if connection.is_closed:
        rabbitmq_connected.set(0)
    else:
        rabbitmq_connected.set(1)
    channel = await connection.channel()
    await channel.set_qos(prefetch_count=1)

    image_queue = await channel.declare_queue("image_tasks", durable=True)
    print("YOLO Worker listening for images...")
    await image_queue.consume(handle_image)
    await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())


