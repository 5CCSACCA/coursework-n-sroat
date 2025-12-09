# syntax=docker/dockerfile:1.4
FROM python:3.13.9

WORKDIR /yolo_service

RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

COPY . .
RUN chmod +x /yolo_service/start.sh
EXPOSE 8000

CMD ["./start.sh"]
