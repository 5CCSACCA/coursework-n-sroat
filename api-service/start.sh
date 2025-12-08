#!/bin/sh
sleep 5
uvicorn api:app --host 0.0.0.0 --port 8000 \
  --ssl-certfile=server.cert \
  --ssl-keyfile=server.key
