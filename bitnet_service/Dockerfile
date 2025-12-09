# syntax=docker/dockerfile:1.4
FROM python:3.13.9

WORKDIR /bitnet_service

RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

COPY . .
RUN chmod 777 ./models/llama-server
ENV LD_LIBRARY_PATH=/bitnet-service/models:$LD_LIBRARY_PATH
RUN chmod +x /start.sh

EXPOSE 8080

CMD ["./start.sh"]
