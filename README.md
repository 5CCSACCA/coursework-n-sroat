#Recipe generator service
This project aims to generate a recipe using ingredients in an image
An image is uploaded to FastAPI where it is then send to a YOLO worker which infers what ingredients are in an image, these ingredients are then sent as a prompt to the BitNet LLM worker which outputs a recipe back to the client
all workers are in seperate docker containers and more workers containers can be created in order to scale up and handle more inputs

## Requirements
python>=3.9

## Installation
1. Clone the repository:

2. git clone https://github.com/5CCSACCA/coursework-n-sroat

3. cd coursework-n-sroat

4. python3 -m venv venv
5. source venv/bin/activate
6. pip install -r requirements.txt

7. hf download microsoft/BitNet-b1.58-2B-4T-gguf --local-dir bitnet-service/models

## Running
1. docker compose build
2. docker compose up -d
3. access the ui at https://localhost:8001/

## If a container crashes

api-service or yolo-service can crash if rabbitmq server isnt up yet in this case wait a few seconds and just run docker compose up -d again