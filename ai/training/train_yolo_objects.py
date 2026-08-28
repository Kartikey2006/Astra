#!/usr/bin/env python3
"""
ASTRA Custom Experiment Object YOLO Training Runner.
Trains Ultralytics YOLO on custom experiment object bounding boxes.

Usage:
  python train_yolo_objects.py --data ../data/datasets/yolo_objects/data.yaml --epochs 50
"""

import os
import sys
import yaml
import argparse

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

def train_yolo(data_yaml: str, base_model: str = "yolov8n.pt", epochs: int = 50, imgsz: int = 640, batch: int = 16):
    if not HAS_YOLO:
        print("[Error] Ultralytics package is not installed. Please run: pip install ultralytics")
        sys.exit(1)

    if not os.path.exists(data_yaml):
        print(f"[Error] data.yaml not found at '{data_yaml}'")
        print("Please extract frames and generate annotations using the ASTRA Dataset Studio first.")
        return

    print("==================================================")
    print("      ASTRA CUSTOM EXPERIMENT OBJECT YOLO TRAIN   ")
    print("==================================================")
    print(f"Data config: {data_yaml}")
    print(f"Base model:  {base_model}")
    print(f"Epochs:      {epochs}")

    model = YOLO(base_model)
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project="./ai/checkpoints",
        name="yolo_experiment_objects",
        exist_ok=True
    )
    print(f"\n✓ Custom YOLO Training Completed!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train custom YOLO detector on experiment objects")
    parser.add_argument("--data", type=str, default="./data/datasets/yolo_objects/data.yaml", help="Path to data.yaml")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Base model checkpoint")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    args = parser.parse_args()

    train_yolo(args.data, args.model, args.epochs)
