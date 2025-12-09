#Recipe generator service
This project aims to generate a recipe using ingredients in an image
An image is uploaded to FastAPI where it is then send to a YOLO worker which infers what ingredients are in an image, these ingredients are then sent as a prompt to the BitNet LLM worker which outputs a recipe back to the client
all workers are in seperate docker containers and more workers containers can be created in order to scale up and handle more inputs

## Requirements
python>=3.9

## Installation
1. Clone the repository:

git clone https://github.com/5CCSACCA/coursework-n-sroat

cd coursework-n-sroat

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

hf download microsoft/BitNet-b1.58-2B-4T-gguf --local-dir bitnet-service/models

## Running
docker compose build
docker compose up -d

## If a container crashes

api-service or yolo-service can crash if rabbitmq server isnt up yet in this case wait a few seconds and just run docker compose up -d again