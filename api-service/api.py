import os
from io import BytesIO
from fastapi import FastAPI, File, UploadFile,WebSocket, BackgroundTasks, Query, Header,HTTPException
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
from bson.objectid import ObjectId


cred = credentials.Certificate("dynamic-chiller-480418-k5-firebase-adminsdk-fbsvc-d16790f1d0.json")

firebase_admin.initialize_app(cred, {
    "storageBucket": "dynamic-chiller-480418-k5.firebasestorage.app"
})

bucket = storage.bucket()
connections = {}

myclient = pymongo.MongoClient("mongodb://mongodb:27017")

mydb = myclient["database"]
requests_col = mydb["requests"]

@asynccontextmanager
async def lifespan(app: FastAPI):
    connection = await aio_pika.connect_robust("amqp://user:password@rabbitmq:5672/")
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



