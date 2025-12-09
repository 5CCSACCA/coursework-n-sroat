import os
from io import BytesIO
from fastapi import FastAPI, File, UploadFile,WebSocket, BackgroundTasks, Query, Header,HTTPException, Response
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image 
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
from bson.objectid import ObjectId
from prometheus_client import Counter , Gauge, generate_latest
from pymongo.errors import PyMongoError
from starlette.websockets import WebSocketDisconnect
from aiormq.exceptions import AMQPConnectionError

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

cred = credentials.Certificate(os.path.join(BASE_DIR,"dynamic-chiller-480418-k5-firebase-adminsdk-fbsvc-d16790f1d0.json"))
TOKEN = "sWjPKycAseIe2TXYKRBaCHfeU34uC7Wutu7iTPjCkXZET6OifFuq82GVupI49fFo"
firebase_admin.initialize_app(cred, {
    "storageBucket": "dynamic-chiller-480418-k5.firebasestorage.app"
})

bucket = storage.bucket()
connections = {}

myclient = pymongo.MongoClient("mongodb://mongodb:27017")

mydb = myclient["database"]
requests_col = mydb["requests"]

images_uploaded = Counter('api_images_uploaded_total', 'Total images uploaded')
images_processed = Counter('db_images_processed_total', 'Total messages processed by database')

rabbitmq_connected = Gauge('api_rabbitmq_connected', 'RabbitMQ connection status (1 = connected, 0 = disconnected)')
mongoDB_connected = Gauge('api_mongoDB_connected', 'MongoDB connection status (1 = connected, 0 = disconnected)')
messages_gauge = Gauge('database_current_detections', 'Number of current messages in database')

@asynccontextmanager
async def lifespan(app: FastAPI):

    connection_attempts = 0

    while True and connection_attempts < 10:
        try:
            connection = await aio_pika.connect_robust("amqp://user:password@rabbitmq:5672/")
            break
        except AMQPConnectionError as e:
            print(f"Connection failed: {e}")
            connection_attempts += 1
            await asyncio.sleep(3)

    channel = await connection.channel()

    await channel.declare_queue("image_tasks", durable=True)
    await channel.declare_queue("bitnet_queue", durable=True)
    completed_queue = await channel.declare_queue("completed", durable=True)

    #send from bitnet to client
    async def on_completed(message: aio_pika.IncomingMessage):
        async with message.process():
            print("received output")
            data = json.loads(message.body)
            user_id = data.get("user_id")
            task_id = data.get("task_id")
            output_url = store_json(data)
            create_document(user_id, task_id, output_url)
            images_processed.inc()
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
        yield  # App run
    finally:
        if hasattr(app.state, "completed_consumer_tag"):
            await channel.basic_cancel(app.state.completed_consumer_tag)
        await channel.close()
        await connection.close()



app = FastAPI(lifespan=lifespan)

app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_FILE = os.path.join(BASE_DIR, "static", "index.html")

@app.get("/", response_class=HTMLResponse)
def root():
    try:
        with open(INDEX_FILE, "r") as f:
            return f.read()
    except Exception as e:
        return HTMLResponse(content=f"<h1>Error loading index.html</h1><p>{e}</p>", status_code=500)
    
@app.get("/metrics")
def metrics(authorization: str = Header(...)):
    if authorization != f"Bearer {TOKEN}":
        raise HTTPException(status_code=401, detail="Unauthorized")
    
    connection = app.state.rabbit_connection
    if connection.is_closed:
        rabbitmq_connected.set(0)
    else:
        rabbitmq_connected.set(1)
    try:
        myclient.admin.command("ping")
        mongoDB_connected.set(1)
        stats = mydb.command("dbstats")
        messages_gauge.set(stats["objects"])
    except PyMongoError:
        mongoDB_connected.set(0)
    data = generate_latest()
    return Response(content=data, media_type="text/plain")
        


YOLO_SERVICE_URL = "http://yolo-service:8000/predict"

def generate_task_id():
    return str(uuid.uuid4())

def create_document(user_id, task_id, output_url):
    output_document = {
    "user_id": user_id,
    "task_id": task_id,
    "url": output_url,
    "uploaded_at": datetime.datetime.now(),
    }
    requests_col.insert_one(output_document)
    return output_document

def delete_document(user_id, file_id):
    requests_col.delete_one({"_id": ObjectId(file_id), "user_id": user_id})
    

def get_json_from_storage(blob_name: str):
    blob = bucket.blob(blob_name)
    json_bytes = blob.download_as_bytes()
    data = json.loads(json_bytes.decode("utf-8"))
    return data

def delete_json_from_storage(blob_name: str):
    blob = bucket.blob(blob_name)
    blob.delete()

def store_json(data):
    json_str = json.dumps(data)
    file_like = BytesIO(json_str.encode("utf-8"))

    bucket = storage.bucket()
    user_id = data.get("user_id")
    task_id = data.get("task_id")
    blob = bucket.blob(f"{user_id}/{task_id}.json")

    blob.upload_from_file(file_like, content_type="application/json")
    return f"{user_id}/{task_id}.json"


@app.get("/files/ui-json")
def files_ui_json(authorization: str = Header(...)):
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid auth header")
    
    token = authorization.split(" ")[1]

    try:
        decoded = auth.verify_id_token(token)
        user_id = decoded["uid"]
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid token")

    files_cursor = requests_col.find({"user_id": user_id}).sort("uploaded_at", -1)
    return [
        {
            "id": str(f["_id"]),
            "datetime": f["uploaded_at"].strftime("%Y-%m-%d %H:%M:%S")
        }
        for f in files_cursor
    ]

@app.get("/files/get-entry")
def get_entry(file_id: str, authorization: str = Header(...)):
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid auth header")
    
    token = authorization.split(" ")[1]

    try:
        decoded = auth.verify_id_token(token)
        user_id = decoded["uid"]
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid token")

    doc = requests_col.find_one({"_id": ObjectId(file_id), "user_id": user_id})
    if not doc:
        raise HTTPException(status_code=404, detail="File not found")
    
    output_url = doc["url"]
    data = get_json_from_storage(output_url)

    return data

@app.delete("/files/delete-entry")
def delete_entry(file_id: str, authorization: str = Header(...)):
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid auth header")
    
    token = authorization.split(" ")[1]

    try:
        decoded = auth.verify_id_token(token)
        user_id = decoded["uid"]
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid token")

    doc = requests_col.find_one({"_id": ObjectId(file_id), "user_id": user_id})
    if not doc:
        raise HTTPException(status_code=404, detail="File not found")
    
    output_url = doc["url"]
    delete_document(user_id, file_id)
    delete_json_from_storage(output_url)
    
    return 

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
    try:
        decoded = auth.verify_id_token(token)
    except Exception:
        # Close connection cleanly
        await websocket.close(code=1008)  # policy violation
        return
    user_id = decoded["uid"]

    connections[user_id] = websocket

    try:
        while True:
            filebytes = await websocket.receive_bytes()
            images_uploaded.inc()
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
    except WebSocketDisconnect:
        pass
    finally:
        connections.pop(user_id, None)



