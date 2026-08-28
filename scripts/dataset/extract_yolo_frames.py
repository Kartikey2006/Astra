#!/usr/bin/env python3
"""
ASTRA Video Frame Extractor for YOLO Object Labeling.
Extracts periodic high-resolution JPEG frames from continuous experiment video for bounding box annotation.

Usage:
  python extract_yolo_frames.py --video ../data/raw/experiment_01.mp4 --interval 1.0
"""

import os
import sys
import argparse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "backend")))
from app.dataset.yolo_dataset_manager import yolo_dataset_manager

def main():
    parser = argparse.ArgumentParser(description="Extract periodic image frames from video for YOLO labeling")
    parser.add_argument("--video", type=str, required=True, help="Video filename or path in data/raw/")
    parser.add_argument("--interval", type=float, default=1.0, help="Sampling interval in seconds (default: 1.0s)")
    parser.add_argument("--prefix", type=str, default=None, help="Optional image filename prefix")
    args = parser.parse_args()

    print(f"==================================================")
    print(f"     EXTRACTING YOLO FRAMES FROM: {os.path.basename(args.video)}")
    print(f"     SAMPLING INTERVAL: {args.interval}s")
    print(f"==================================================")

    try:
        frames = yolo_dataset_manager.extract_frames_from_video(
            video_filename=args.video,
            sampling_interval_sec=args.interval,
            output_prefix=args.prefix
        )
        print(f"✓ Extracted {len(frames)} frames into 'data/processed/object_frames/'")
    except Exception as e:
        print(f"✗ Extraction failed: {e}")

if __name__ == "__main__":
    main()
