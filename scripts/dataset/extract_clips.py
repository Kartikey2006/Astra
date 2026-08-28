#!/usr/bin/env python3
"""
ASTRA CLI Video Clip Segmentation Tool.
Extracts short temporal action clips from continuous raw experiment videos using JSON annotations.

Usage:
  python extract_clips.py --video ../data/raw/experiment_01.mp4 --annotations ../data/raw/sample_annotations.json
"""

import os
import sys
import json
import argparse

# Add backend directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "backend")))
from app.dataset.har_dataset_manager import har_dataset_manager

def main():
    parser = argparse.ArgumentParser(description="ASTRA Temporal Video Clip Extractor")
    parser.add_argument("--video", type=str, required=True, help="Path or filename of raw continuous video")
    parser.add_argument("--annotations", type=str, required=True, help="Path to JSON annotations file")
    args = parser.parse_args()

    if not os.path.exists(args.annotations):
        print(f"[Error] Annotations file '{args.annotations}' not found.")
        sys.exit(1)

    with open(args.annotations, "r") as f:
        data = json.load(f)

    anns = data.get("annotations", data)
    subject_id = data.get("subject_id", "Subject_01")
    session_id = data.get("session_id", "Session_01")

    print(f"==================================================")
    print(f"      EXTRACTING CLIPS FROM: {os.path.basename(args.video)}")
    print(f"      SESSION: {session_id} | SUBJECT: {subject_id}")
    print(f"==================================================")

    count = 0
    for ann in anns:
        label = ann["label"]
        start_sec = float(ann["start_time"])
        end_sec = float(ann["end_time"])

        try:
            entry = har_dataset_manager.extract_clip(
                source_video=args.video,
                start_sec=start_sec,
                end_sec=end_sec,
                label=label,
                subject_id=subject_id,
                session_id=session_id
            )
            print(f"  [OK] [{entry['clip_id']}] {label:<22} | {start_sec:05.1f}s -> {end_sec:05.1f}s ({entry['duration_seconds']}s) -> {entry['clip_filename']}")
            count += 1
        except Exception as e:
            print(f"  [FAIL] Failed to extract {label} ({start_sec}-{end_sec}s): {e}")

    print(f"\n[Completed] Successfully extracted {count} temporal clips.")

if __name__ == "__main__":
    main()
