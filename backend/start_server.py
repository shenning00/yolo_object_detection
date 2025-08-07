#!/usr/bin/env python3
"""
Start the YOLOv8 inference API server
"""
import os
import sys
sys.path.append('.')

# Set configuration
os.environ['CONFIG_PATH'] = 'models/configs/inference_config.yaml'
os.environ['MODEL_PATH'] = 'models/checkpoints/yolov8n.pt'

from api.app import run_server

if __name__ == "__main__":
    print("🚀 Starting YOLOv8 Inference API Server...")
    print(f"📁 Config: {os.getenv('CONFIG_PATH')}")
    print(f"🤖 Model: {os.getenv('MODEL_PATH')}")
    run_server(host="0.0.0.0", port=8000, reload=False)