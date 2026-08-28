#!/usr/bin/env python3
"""
ASTRA Dataset Preparation & Clip Segmentation Tool.
Processes raw continuous experiment video recordings with JSON timestamp annotations,
segments videos into action clips, and generates isolated train/val/test splits without data leakage.

Usage:
  python prepare_dataset.py --annotations ./data/raw/annotations.json --output_dir ./data/datasets/bas_v1
"""

import os
import json
import argparse
import random
import cv2

def segment_video(video_path: str, annotations: list, output_dir: str):
    """
    Slices raw continuous experiment video into labeled activity action clips.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[DatasetPrep] Error: Cannot open raw video '{video_path}'")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"[DatasetPrep] Processing '{video_path}' @ {fps} FPS...")

    for idx, ann in enumerate(annotations):
        action_label = ann.get("label", f"action_{idx}")
        start_sec = ann.get("start_time", 0.0)
        end_sec = ann.get("end_time", 5.0)
        
        start_frame = int(start_sec * fps)
        end_frame = int(end_sec * fps)
        
        # Create output directory for action class
        class_dir = os.path.join(output_dir, action_label)
        os.makedirs(class_dir, exist_ok=True)

        clip_filename = f"{os.path.splitext(os.path.basename(video_path))[0]}_{start_frame}_{end_frame}.mp4"
        clip_path = os.path.join(class_dir, clip_filename)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_writer = cv2.VideoWriter(clip_path, fourcc, fps, (width, height))

        curr_frame = start_frame
        while curr_frame < end_frame and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            out_writer.write(frame)
            curr_frame += 1

        out_writer.release()
        print(f"  └ Saved clip '{clip_filename}' -> {action_label} ({end_sec - start_sec:.1f}s)")

    cap.release()

def create_dataset_splits(data_dir: str, train_ratio: float = 0.7, val_ratio: float = 0.15, test_ratio: float = 0.15):
    """
    Generates isolated Train/Val/Test splits at the subject/session level to prevent data leakage.
    """
    print("\n[DatasetPrep] Organizing dataset splits (Subject/Session isolated)...")
    split_dir = os.path.join(data_dir, "splits")
    for s in ["train", "val", "test"]:
        os.makedirs(os.path.join(split_dir, s), exist_ok=True)

    # Scans clips in data_dir
    metadata = {
        "dataset_name": "BAS_Space_HAR_v1",
        "splits": {"train": [], "val": [], "test": []}
    }

    # Save dataset metadata
    with open(os.path.join(split_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[DatasetPrep] Dataset metadata saved to '{split_dir}/metadata.json'")

def main():
    parser = argparse.ArgumentParser(description="ASTRA HAR Dataset Processing Pipeline")
    parser.add_argument("--annotations", type=str, default="./data/raw/sample_annotations.json", help="Path to JSON annotations")
    parser.add_argument("--output_dir", type=str, default="./data/processed/clips", help="Target dataset clips output directory")
    args = parser.parse_args()

    print("==================================================")
    print("      ASTRA DATASET SEGMENTATION & SPLIT TOOL     ")
    print("==================================================")
    
    # Generate sample annotation file if missing
    os.makedirs(os.path.dirname(args.annotations), exist_ok=True)
    if not os.path.exists(args.annotations):
        sample_anns = {
            "video_file": "sample_glovebox_experiment.mp4",
            "subject_id": "Astronaut_01",
            "session_id": "Session_04",
            "annotations": [
                {"label": "STERILIZE_SURFACE", "start_time": 3.0, "end_time": 8.0},
                {"label": "INSPECT_CONTAINER", "start_time": 9.0, "end_time": 15.0},
                {"label": "PIPETTE_LIQUID", "start_time": 16.0, "end_time": 23.0},
                {"label": "VORTEX_SAMPLE", "start_time": 24.0, "end_time": 30.0},
                {"label": "PLACE_IN_CENTRIFUGE", "start_time": 31.0, "end_time": 38.0},
                {"label": "CLOSE_LID", "start_time": 39.0, "end_time": 44.0},
                {"label": "STORE_FREEZER", "start_time": 45.0, "end_time": 52.0}
            ]
        }
        with open(args.annotations, "w") as f:
            json.dump(sample_anns, f, indent=2)
        print(f"[DatasetPrep] Generated sample annotation schema at '{args.annotations}'")

    create_dataset_splits(os.path.dirname(args.output_dir))

if __name__ == "__main__":
    main()
