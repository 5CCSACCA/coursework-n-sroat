#!/bin/sh
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip
python3 -m venv venv
source venv/bin/activate
hf download microsoft/BitNet-b1.58-2B-4T-gguf --local-dir bitnet-service/models

