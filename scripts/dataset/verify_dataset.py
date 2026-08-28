#!/usr/bin/env python3
"""
ASTRA Dataset Health & Quality Verification Tool.
Inspects HAR and YOLO datasets for corrupted files, duration statistics,
class balance, and train/val/test split counts.

Usage:
  python verify_dataset.py
"""

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "backend")))
from app.dataset.har_dataset_manager import har_dataset_manager
from app.dataset.yolo_dataset_manager import yolo_dataset_manager

def main():
    print("==================================================")
    print("       ASTRA DATASET QUALITY & HEALTH REPORT      ")
    print("==================================================")

    # 1. HAR Dataset Report
    print("\n--- 1. HUMAN ACTIVITY RECOGNITION (HAR) DATASET ---")
    har_stats = har_dataset_manager.get_dataset_statistics()
    print(f"Total Extracted Action Clips: {har_stats['total_clips']}")
    print(f"Corrupted / Unreadable Clips: {har_stats['corrupted_clips_count']}")
    
    dur = har_stats['duration_stats']
    print(f"Clip Duration Stats: Min={dur['min_sec']}s | Mean={dur['mean_sec']}s | Max={dur['max_sec']}s")

    print("\nClass Distribution:")
    for cls, count in har_stats['class_distribution'].items():
        bar = "#" * min(30, count)
        print(f"  {cls:<25} : {count:3d} {bar}")

    splits = har_stats['split_counts']
    print(f"\nSplit Distribution: Train={splits['train']} | Val={splits['val']} | Test={splits['test']}")
    print(f"Ready for Model Training: {'YES [READY]' if har_stats['is_dataset_ready_for_training'] else 'NO [NOT READY] (requires >= 20 clips and 0 corrupted files)'}")

    # 2. Custom Experiment Object (YOLO) Dataset Report
    print("\n--- 2. CUSTOM EXPERIMENT OBJECTS (YOLO) DATASET ---")
    yolo_stats = yolo_dataset_manager.get_dataset_stats()
    print(f"Total Extracted Images: {yolo_stats['total_images']}")
    print(f"Total Bounding Box Annotations: {yolo_stats['total_annotations']}")
    
    print("\nObject Class Annotations:")
    for cls, count in yolo_stats['class_counts'].items():
        print(f"  {cls:<25} : {count:3d}")

    y_splits = yolo_stats['split_image_counts']
    print(f"\nYOLO Split Images: Train={y_splits['train']} | Val={y_splits['val']} | Test={y_splits['test']}")
    print(f"data.yaml Config: {yolo_stats['data_yaml_path']}")
    print(f"Ready for YOLO Training: {'YES [READY]' if yolo_stats['is_ready_for_training'] else 'NO [NOT READY] (requires >= 30 images and >= 50 annotations)'}")
    print("\n==================================================")

if __name__ == "__main__":
    main()
