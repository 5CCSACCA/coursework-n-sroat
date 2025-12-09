import asyncio
import aio_pika
import httpx
import json
import sys
import os 
from httpx import RequestError, ReadTimeout
from prometheus_client import Counter , Histogram , Gauge, start_http_server
import time
from aiormq.exceptions import AMQPConnectionError

RABBITMQ_URL = "amqp://user:password@rabbitmq:5672/"

prompts_processed = Counter('worker_prompts_processed_total', 'Total prompts processed by BitNet worker')
inference_time = Histogram('bitnet_worker_inference_seconds', 'Time taken for BitNet inference')
rabbitmq_connected = Gauge('bitnet_worker_rabbitmq_connected', 'RabbitMQ connection status (1 = connected, 0 = disconnected)')

start_http_server (8003)

async def get_health():
    url = "http://127.0.0.1:8080/health"
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(url, timeout=10)
        except ReadTimeout:
            print("Request timed out, server not up yet.")
            return False
        except RequestError as e:
            print(f"Request failed: {e}")
            return False

        if response.status_code == 200:
            data = response.json()
            if data.get("status") == "ok":
                print("Server is ready")
                return True
        elif response.status_code == 503:
            data = response.json()
            error_message = data.get("error", {}).get("message", "Unknown error")
            print(f"Server not ready: {error_message}")
            return False
        else:
            print(f"Unexpected status code: {response.status_code}")
            return False


async def ask_llm(prompt: str, n_predict: int = 200):
    url = "http://127.0.0.1:8080/completion"
    payload = {"prompt": prompt, "n_predict": n_predict}

    async with httpx.AsyncClient() as client:
        try:
            start_time = time.time()
            response = await client.post(url, json=payload, timeout=180)
            inference_time.observe(time.time()-start_time)
            response.raise_for_status()  
            data = response.json()
            prompts_processed.inc()
            return data.get("content", "")
        except ReadTimeout:
            print("Request timed out, server down.")
            return False
        except RequestError as e:
            print(f"Request failed: {e}")
            return False

async def consume_queue():
    connection_attempts = 0
    while True and connection_attempts < 10:
        try:
            connection = await aio_pika.connect_robust(RABBITMQ_URL)
            break
        except AMQPConnectionError as e:
            print(f"Connection failed: {e}")
            connection_attempts += 1
            await asyncio.sleep(3)
    connection = await aio_pika.connect_robust(RABBITMQ_URL)
    channel = await connection.channel()

    bitnet_queue = await channel.declare_queue("bitnet_queue", durable=True)
    completed_queue = await channel.declare_queue("completed", durable=True)

    if connection.is_closed:
        rabbitmq_connected.set(0)
    else:
        rabbitmq_connected.set(1)

    async def on_message(message: aio_pika.IncomingMessage):
        async with message.process():
            print("Received prompt")
            request = json.loads(message.body)
            prompt = request.get("prompt")
            print("The prompt is:",prompt)
            request["response"] = await ask_llm(prompt)
            print("LLM response:", request["response"])

            # Publish to completed queue
            await channel.default_exchange.publish(
                aio_pika.Message(
                    body=json.dumps(request).encode(),
                    delivery_mode=aio_pika.DeliveryMode.PERSISTENT
                ),
                routing_key="completed"
            )
            print("Published message to 'completed' queue")

    await bitnet_queue.consume(on_message, no_ack=False)
    print("Consumer started. Waiting for messages...")

    await asyncio.Future()

async def wait_for_server(interval: int = 5):
    while True:
        if await get_health():
            break
        await asyncio.sleep(interval)
    print("Server is running")

async def main():
    await wait_for_server(interval=5)
    await consume_queue() 

if __name__ == "__main__":
    print("bitnet running")
    asyncio.run(main())