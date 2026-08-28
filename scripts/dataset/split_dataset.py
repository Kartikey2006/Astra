#!/usr/bin/env python3
"""
ASTRA Session-Isolated Dataset Splitter Tool.
Generates train, validation, and test splits grouped by session/recording ID
to strictly prevent temporal data leakage.

Usage:
  python split_dataset.py --train 0.70 --val 0.15 --test 0.15
"""

import os
import sys
import argparse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "backend")))
from app.dataset.har_dataset_manager import har_dataset_manager

def main():
    parser = argparse.ArgumentParser(description="ASTRA Session-Isolated Dataset Splitter")
    parser.add_argument("--train", type=float, default=0.70, help="Train ratio (default: 0.70)")
    parser.add_argument("--val", type=float, default=0.15, help="Validation ratio (default: 0.15)")
    parser.add_argument("--test", type=float, default=0.15, help="Test ratio (default: 0.15)")
    args = parser.parse_args()

    print("==================================================")
    print("      ASTRA SESSION-ISOLATED DATASET SPLITTER     ")
    print("==================================================")
    print(f"Split Ratios: Train={args.train*100:.0f}%, Val={args.val*100:.0f}%, Test={args.test*100:.0f}%\n")

    res = har_dataset_manager.generate_splits(
        train_ratio=args.train,
        val_ratio=args.val,
        test_ratio=args.test
    )

    if res.get("status") == "SUCCESS":
        print(f"[OK] Split Generation Completed Successfully!")
        print(f"  - Total Clips Processed: {res['total_clips']}")
        print(f"  - Unique Sessions: {res['sessions_count']}")
        print(f"  - Train Clips: {res['train_clips']}")
        print(f"  - Val Clips:   {res['val_clips']}")
        print(f"  - Test Clips:  {res['test_clips']}")
        print(f"  - Target Directory: {res['split_dir']}")
    else:
        print(f"[STATUS] Split generation: {res}")

if __name__ == "__main__":
    main()
