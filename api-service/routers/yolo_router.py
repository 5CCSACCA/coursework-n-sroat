import requests
from fastapi import APIRouter, UploadFile, File

router = APIRouter(prefix="/yolo", tags=["YOLO"])
YOLO_SERVICE_URL = "http://yolo-service:8000/predict"

@router.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    response = requests.post(
        YOLO_SERVICE_URL,
        files={"file": (file.filename, image_bytes, file.content_type)}
    )
    return response.json()
