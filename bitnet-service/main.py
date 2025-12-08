import asyncio
import aio_pika
import httpx
import json
import sys
import os 
from httpx import RequestError, ReadTimeout
RABBITMQ_URL = "amqp://user:password@localhost:5672/"



async def test_health():
    url = "http://127.0.0.1:8080/health"
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(url, timeout=10)
        except ReadTimeout:
            print("Request timed out, server is not ready yet.")
            return False
        except RequestError as e:
            print(f"Request failed: {e}")
            return False

        if response.status_code == 200:
            data = response.json()
            if data.get("status") == "ok":
                print("Server is ready!")
                return True
        elif response.status_code == 503:
            data = response.json()
            error_message = data.get("error", {}).get("message", "Unknown error")
            print(f"Server not ready: {error_message}")
            return False
        else:
            print(f"Unexpected status code: {response.status_code}")
            return False


async def ask_llm(prompt: str, n_predict: int = 200) -> str:
    url = "http://127.0.0.1:8080/completion"
    payload = {"prompt": prompt, "n_predict": n_predict}

    async with httpx.AsyncClient() as client:
        response = await client.post(url, json=payload, timeout=30)
        response.raise_for_status()  
        data = response.json()
        return data.get("content", "")

async def consume_queue():
    connection = await aio_pika.connect_robust(RABBITMQ_URL)
    channel = await connection.channel()
    bitnet_queue = await channel.declare_queue("bitnet_queue", durable=True)
    completed_queue = await channel.declare_queue("completed", durable=True)

    async def on_message(message: aio_pika.IncomingMessage):
        async with message.process():
            print("Received prompt")
            request = json.loads(message.body)
            prompt = request.get("prompt")
            print("The prompt is:",prompt)
            request["response"] = await ask_llm(prompt)
            print("LLM response:", request["response"])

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
        if await test_health():
            break
        await asyncio.sleep(interval)
    print("Server is running")

async def main():
    await wait_for_server(interval=5)
    await consume_queue() 

if __name__ == "__main__":
    print("bitnet running")
    asyncio.run(main())