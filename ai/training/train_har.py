#!/usr/bin/env python3
"""
ASTRA PyTorch Temporal HAR Training Pipeline.
Trains lightweight spatial-temporal model on segmented BAS experiment clips.

Usage:
  python train_har.py --config ./config.yaml
"""

import os
import sys
import yaml
import cv2
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Add backend to path for base model class
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "backend")))
from app.har.local_har import LightweightTemporalHAR

class VideoClipDataset(Dataset):
    """
    PyTorch Dataset for temporal action clips structured as:
    dataset_root/
        ACTION_NAME_01/
            clip_01.mp4
        ACTION_NAME_02/
            clip_02.mp4
    """
    def __init__(self, split_dir: str, class_names: list, window_size: int = 16, img_size: tuple = (112, 112)):
        self.split_dir = split_dir
        self.class_names = class_names
        self.class_to_idx = {name: idx for idx, name in enumerate(class_names)}
        self.window_size = window_size
        self.img_size = img_size
        self.samples = []

        if os.path.exists(split_dir):
            for cls_name in os.listdir(split_dir):
                cls_path = os.path.join(split_dir, cls_name)
                if os.path.isdir(cls_path) and cls_name in self.class_to_idx:
                    for fname in os.listdir(cls_path):
                        if fname.lower().endswith((".mp4", ".avi")):
                            self.samples.append((os.path.join(cls_path, fname), self.class_to_idx[cls_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, label_idx = self.samples[idx]
        cap = cv2.VideoCapture(video_path)
        frames = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            # Resize and convert to RGB
            frame = cv2.resize(frame, self.img_size)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        cap.release()

        total_frames = len(frames)
        if total_frames == 0:
            # Fallback black frames
            frames = [np.zeros((self.img_size[0], self.img_size[1], 3), dtype=np.uint8) for _ in range(self.window_size)]
        elif total_frames < self.window_size:
            # Pad by repeating last frame
            while len(frames) < self.window_size:
                frames.append(frames[-1])
        else:
            # Uniform temporal sampling
            indices = np.linspace(0, total_frames - 1, self.window_size, dtype=int)
            frames = [frames[i] for i in indices]

        # Convert to tensor [T, C, H, W] normalized to [0, 1]
        tensor_frames = np.stack(frames, axis=0).astype(np.float32) / 255.0  # [T, H, W, C]
        tensor_frames = np.transpose(tensor_frames, (0, 3, 1, 2))  # [T, C, H, W]

        return torch.tensor(tensor_frames, dtype=torch.float32), torch.tensor(label_idx, dtype=torch.long)

def train(config_path: str = "./config.yaml"):
    if not os.path.exists(config_path):
        config_path = os.path.join(os.path.dirname(__file__), "config.yaml")

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)["har_model"]

    dataset_root = cfg.get("dataset_root", "./data/datasets/har_splits")
    train_dir = os.path.join(dataset_root, "train")
    val_dir = os.path.join(dataset_root, "val")
    class_names = cfg.get("class_names", [])

    print("==================================================")
    print("      ASTRA PYTORCH TEMPORAL HAR TRAINING         ")
    print("==================================================")
    print(f"Classes ({len(class_names)}): {', '.join(class_names[:5])}...")
    print(f"Dataset root: {dataset_root}")

    train_dataset = VideoClipDataset(train_dir, class_names, window_size=cfg["temporal_window_size"])
    val_dataset = VideoClipDataset(val_dir, class_names, window_size=cfg["temporal_window_size"])

    print(f"Train samples count: {len(train_dataset)}")
    print(f"Val samples count:   {len(val_dataset)}")

    if len(train_dataset) == 0:
        print("\n[Notice] No training clips found in dataset directory!")
        print("Please extract action clips using the ASTRA Dataset Studio or extract_clips.py before running training.")
        return

    train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg["batch_size"], shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() and cfg["device"] != "cpu" else "cpu")
    print(f"Training on device: {device}")

    model = LightweightTemporalHAR(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])

    best_val_acc = 0.0
    checkpoint_dir = cfg["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)
    save_path = os.path.join(checkpoint_dir, cfg["save_filename"])

    epochs = cfg["epochs"]
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == targets.data).item()
            total += targets.size(0)

        train_acc = (correct / total) * 100.0 if total > 0 else 0.0
        train_loss = running_loss / total if total > 0 else 0.0

        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.1f}%")

    # Save final model checkpoint
    torch.save({
        "state_dict": model.state_dict(),
        "class_names": class_names,
        "config": cfg
    }, save_path)
    print(f"\n✓ Training completed. Checkpoint saved to: '{save_path}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ASTRA Temporal HAR Model")
    parser.add_argument("--config", type=str, default="./config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    train(args.config)
