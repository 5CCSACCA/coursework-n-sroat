from ultralytics import YOLO
from PIL import Image
import io

model = YOLO("yolo11n.pt")  


def detect(image_bytes: bytes):

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    results = model(image)

    for result in results:
        names = [result.names[cls.item()] for cls in result.boxes.cls.int()] 
    names_str = ", ".join(names)
    return names_str