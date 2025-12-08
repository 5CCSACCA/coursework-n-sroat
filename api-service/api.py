import os

from fastapi import FastAPI, File, UploadFile,WebSocket, BackgroundTasks, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image 
from routers import upload, yolo_router
import uuid
import json
import aio_pika
from contextlib import asynccontextmanager
import firebase_admin
from firebase_admin import credentials, storage,auth
import pymongo 
import datetime
import httpx
import asyncio
import base64

cred = credentials.Certificate("dynamic-chiller-480418-k5-firebase-adminsdk-fbsvc-d16790f1d0.json")
firebase_admin.initialize_app(cred, {
    "storageBucket": "dynamic-chiller-480418-k5.firebasestorage.app"
})

bucket = storage.bucket()
connections = {}
myclient = pymongo.MongoClient("mongodb://localhost:27017/")

mydb = myclient["database"]
requests_col = mydb["requests"]
output_col = mydb["outputs"]

@asynccontextmanager
async def lifespan(app: FastAPI):
    connection = await aio_pika.connect_robust("amqp://user:password@rabbitmq:5672/")
    channel = await connection.channel()

    await channel.declare_queue("image_tasks", durable=True)
    await channel.declare_queue("bitnet_queue", durable=True)
    completed_queue = await channel.declare_queue("completed", durable=True)

    async def on_completed(message: aio_pika.IncomingMessage):
        async with message.process():
            print("received output")
            data = json.loads(message.body)
            user_id = data.get("user_id")
            websocket = connections.get(user_id)
            if websocket:
                await websocket.send_json(data)
            else:
                print(f"No WebSocket found for user {user_id}")

    consumer_tag = await completed_queue.consume(on_completed)

    app.state.rabbit_connection = connection
    app.state.rabbit_channel = channel
    app.state.completed_consumer_tag = consumer_tag

    try:
        yield  # App runs here
    finally:
        if hasattr(app.state, "completed_consumer_tag"):
            await channel.basic_cancel(app.state.completed_consumer_tag)
        await channel.close()
        await connection.close()



app = FastAPI(lifespan=lifespan)
app.include_router(yolo_router.router)
app.mount("/static", StaticFiles(directory="static"), name="static")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_FILE = os.path.join(BASE_DIR, "static", "index.html")

@app.get("/", response_class=HTMLResponse)
def root():
    try:
        with open(INDEX_FILE, "r") as f:
            return f.read()
    except Exception as e:
        return HTMLResponse(content=f"<h1>Error loading index.html</h1><p>{e}</p>", status_code=500)

YOLO_SERVICE_URL = "http://yolo-service:8000/predict"
def upload_output_file(content: str, filename: str = None) -> str:
    if filename is None:
        filename = f"outputs/task_{uuid.uuid4()}.txt"

    blob = bucket.blob(filename)

    blob.upload_from_string(content)

    blob.make_public()

    return blob.public_url

def generate_task_id():
    return str(uuid.uuid4())

def create_document(user_id, task_id, output_url,):
    output_document = {
    "task_id": task_id,
    "user_id": user_id,
    "output_text": output_url,
    "created_at": datetime.datetime.now(),
    }
    return output_document

async def predict(filebytes: bytes, user_id: str, task_id: str):
    async with httpx.AsyncClient() as client:
        files = {
            "file": (filebytes)
        }
        data = {
            "user_id": user_id,
            "task_id": task_id
        }
        client.post(YOLO_SERVICE_URL, files=files, data=data)

@app.websocket("/ws/")
async def websocket_endpoint(websocket: WebSocket, token: str = Query(...)):
    await websocket.accept()
    decoded = auth.verify_id_token(token)
    user_id = decoded["uid"]
    
    connections[user_id] = websocket

    try:
        while True:
            filebytes = await websocket.receive_bytes()
            task_id = str(uuid.uuid4())

            payload = {
                "task_id": task_id,
                "user_id": user_id,
                "image": base64.b64encode(filebytes).decode(), 
            }

            channel = websocket.app.state.rabbit_channel

            await channel.default_exchange.publish(
                aio_pika.Message(
                    body=json.dumps(payload).encode(),
                    delivery_mode=aio_pika.DeliveryMode.PERSISTENT
                ),
                routing_key="image_tasks", 
            )

            await websocket.send_text(f"Task {task_id} sent to Bitnet")

    finally:
        connections.pop(user_id, None)



