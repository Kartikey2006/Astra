import os
import json
import csv
import cv2
import time
import shutil
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

class HARDatasetManager:
    """
    Local Human Activity Recognition (HAR) Dataset Manager.
    Handles video clip segmentation, session-isolated splits,
    corruption checks, class distribution statistics, and metadata exports.
    """

    def __init__(self, data_root: str = "./data"):
        self.data_root = data_root
        self.raw_dir = os.path.join(data_root, "raw")
        self.processed_dir = os.path.join(data_root, "processed", "har_clips")
        self.splits_dir = os.path.join(data_root, "datasets", "har_splits")
        self.config_dir = os.path.join(data_root, "config")
        self.metadata_file = os.path.join(data_root, "processed", "har_metadata.json")
        self.metadata_csv = os.path.join(data_root, "processed", "har_metadata.csv")

        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        os.makedirs(self.splits_dir, exist_ok=True)
        os.makedirs(self.config_dir, exist_ok=True)

        self._ensure_config()

    def _ensure_config(self):
        cfg_path = os.path.join(self.config_dir, "dataset_classes.json")
        if not os.path.exists(cfg_path):
            default_cfg = {
                "version": "1.0.0",
                "har_activity_classes": ["STERILIZE_SURFACE", "INSPECT_CONTAINER", "PIPETTE_LIQUID", "VORTEX_SAMPLE", "PLACE_IN_CENTRIFUGE", "CLOSE_LID", "STORE_FREEZER"],
                "experiment_object_classes": ["SAMPLE_VIAL", "PIPETTE", "CENTRIFUGE", "VORTEX_MIXER", "ETHANOL_WIPE", "MELFI_FREEZER"]
            }
            with open(cfg_path, "w") as f:
                json.dump(default_cfg, f, indent=2)

    def get_classes(self) -> Dict[str, List[str]]:
        cfg_path = os.path.join(self.config_dir, "dataset_classes.json")
        try:
            with open(cfg_path, "r") as f:
                return json.load(f)
        except Exception:
            return {"har_activity_classes": [], "experiment_object_classes": []}

    def update_classes(self, har_classes: Optional[List[str]] = None, object_classes: Optional[List[str]] = None):
        cfg = self.get_classes()
        if har_classes is not None:
            cfg["har_activity_classes"] = list(dict.fromkeys(har_classes))
        if object_classes is not None:
            cfg["experiment_object_classes"] = list(dict.fromkeys(object_classes))
        cfg_path = os.path.join(self.config_dir, "dataset_classes.json")
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2)
        return cfg

    def list_raw_videos(self) -> List[Dict[str, Any]]:
        videos = []
        if os.path.exists(self.raw_dir):
            for fname in os.listdir(self.raw_dir):
                if fname.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                    fpath = os.path.join(self.raw_dir, fname)
                    cap = cv2.VideoCapture(fpath)
                    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                    duration = round(frames / fps, 2) if fps > 0 else 0.0
                    cap.release()

                    videos.append({
                        "filename": fname,
                        "path": fpath,
                        "size_mb": round(os.path.getsize(fpath) / (1024 * 1024), 2),
                        "fps": round(fps, 2),
                        "duration_seconds": duration
                    })
        return videos

    def extract_clip(
        self,
        source_video: str,
        start_sec: float,
        end_sec: float,
        label: str,
        subject_id: str = "Subject_01",
        session_id: str = "Session_01"
    ) -> Dict[str, Any]:
        """
        Slices a temporal video clip from raw source video and records metadata.
        """
        source_path = os.path.join(self.raw_dir, source_video) if not os.path.isabs(source_video) else source_video
        if not os.path.exists(source_path):
            raise FileNotFoundError(f"Source video '{source_video}' not found in raw directory.")

        if end_sec <= start_sec:
            raise ValueError("End timestamp must be strictly greater than start timestamp.")

        cap = cv2.VideoCapture(source_path)
        if not cap.isOpened():
            raise IOError(f"Could not open video file '{source_path}'.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        start_frame = max(0, int(start_sec * fps))
        end_frame = min(total_frames, int(end_sec * fps))

        # Output folder for label
        label_dir = os.path.join(self.processed_dir, label)
        os.makedirs(label_dir, exist_ok=True)

        base_name = os.path.splitext(os.path.basename(source_video))[0]
        clip_name = f"{base_name}_{label}_{int(start_sec*10)}_{int(end_sec*10)}.mp4"
        clip_path = os.path.join(label_dir, clip_name)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(clip_path, fourcc, fps, (width, height))

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        curr = start_frame
        frames_written = 0

        while curr < end_frame and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            out.write(frame)
            frames_written += 1
            curr += 1

        out.release()
        cap.release()

        duration = round(frames_written / fps, 2)

        # Metadata record
        entry = {
            "clip_id": f"CLIP_{int(time.time() * 1000)}",
            "clip_filename": clip_name,
            "clip_path": clip_path,
            "label": label,
            "source_video": os.path.basename(source_video),
            "start_seconds": start_sec,
            "end_seconds": end_sec,
            "duration_seconds": duration,
            "fps": round(fps, 2),
            "resolution": f"{width}x{height}",
            "frames_count": frames_written,
            "subject_id": subject_id,
            "session_id": session_id,
            "created_at": datetime.now(timezone.utc).isoformat()
        }

        self._save_metadata_entry(entry)
        return entry

    def _save_metadata_entry(self, entry: Dict[str, Any]):
        # 1. Update JSON metadata
        records = self.get_all_metadata()
        records.append(entry)
        with open(self.metadata_file, "w") as f:
            json.dump(records, f, indent=2)

        # 2. Append to CSV
        csv_exists = os.path.exists(self.metadata_csv)
        with open(self.metadata_csv, "a", newline="") as f:
            writer = csv.writer(f)
            if not csv_exists:
                writer.writerow(["ClipID", "ClipFilename", "Label", "SourceVideo", "StartSec", "EndSec", "DurationSec", "FPS", "Resolution", "SubjectID", "SessionID", "CreatedAt"])
            writer.writerow([
                entry["clip_id"],
                entry["clip_filename"],
                entry["label"],
                entry["source_video"],
                entry["start_seconds"],
                entry["end_seconds"],
                entry["duration_seconds"],
                entry["fps"],
                entry["resolution"],
                entry["subject_id"],
                entry["session_id"],
                entry["created_at"]
            ])

    def get_all_metadata(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.metadata_file):
            return []
        try:
            with open(self.metadata_file, "r") as f:
                return json.load(f)
        except Exception:
            return []

    def generate_splits(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15
    ) -> Dict[str, Any]:
        """
        Splits dataset strictly by recording / session ID to prevent data leakage.
        """
        metadata = self.get_all_metadata()
        if not metadata:
            return {"status": "EMPTY", "message": "No clips available to split."}

        # Group clips by session/source recording
        sessions = {}
        for item in metadata:
            sess = item.get("session_id") or item.get("source_video") or "default_session"
            if sess not in sessions:
                sessions[sess] = []
            sessions[sess].append(item)

        unique_sessions = list(sessions.keys())
        num_sessions = len(unique_sessions)

        # Clean destination split directories
        for s in ["train", "val", "test"]:
            s_dir = os.path.join(self.splits_dir, s)
            if os.path.exists(s_dir):
                shutil.rmtree(s_dir)
            os.makedirs(s_dir, exist_ok=True)

        split_assignment = {"train": [], "val": [], "test": []}

        if num_sessions == 1:
            # Single session: assign clips chronologically (first 70% train, next 15% val, last 15% test) to prevent random shuffle leakage
            all_clips = sorted(metadata, key=lambda x: x["start_seconds"])
            n = len(all_clips)
            idx_train = int(n * train_ratio)
            idx_val = int(n * (train_ratio + val_ratio))

            split_assignment["train"] = all_clips[:idx_train]
            split_assignment["val"] = all_clips[idx_train:idx_val]
            split_assignment["test"] = all_clips[idx_val:]
        else:
            # Multi-session: assign whole sessions
            n_train = max(1, int(num_sessions * train_ratio))
            n_val = max(1, int(num_sessions * val_ratio)) if num_sessions > 2 else 0

            train_sessions = unique_sessions[:n_train]
            val_sessions = unique_sessions[n_train:n_train + n_val]
            test_sessions = unique_sessions[n_train + n_val:]

            for sess in train_sessions:
                split_assignment["train"].extend(sessions[sess])
            for sess in val_sessions:
                split_assignment["val"].extend(sessions[sess])
            for sess in test_sessions:
                split_assignment["test"].extend(sessions[sess])

        # Copy clips into categorized action folders inside train/val/test
        for split_name, clips in split_assignment.items():
            for clip in clips:
                label = clip["label"]
                target_dir = os.path.join(self.splits_dir, split_name, label)
                os.makedirs(target_dir, exist_ok=True)
                src_path = clip["clip_path"]
                if os.path.exists(src_path):
                    dst_path = os.path.join(target_dir, clip["clip_filename"])
                    shutil.copy2(src_path, dst_path)

        summary = {
            "status": "SUCCESS",
            "train_clips": len(split_assignment["train"]),
            "val_clips": len(split_assignment["val"]),
            "test_clips": len(split_assignment["test"]),
            "total_clips": len(metadata),
            "sessions_count": num_sessions,
            "split_dir": self.splits_dir
        }

        # Save split manifest
        with open(os.path.join(self.splits_dir, "split_manifest.json"), "w") as f:
            json.dump(summary, f, indent=2)

        return summary

    def get_dataset_statistics(self) -> Dict[str, Any]:
        """
        Evaluates dataset health, corruption, class distributions, and clip duration statistics.
        """
        metadata = self.get_all_metadata()
        total_clips = len(metadata)

        class_distribution = {}
        durations = []
        corrupted_count = 0
        corrupted_files = []

        # Check classes
        classes_cfg = self.get_classes().get("har_activity_classes", [])
        for c in classes_cfg:
            class_distribution[c] = 0

        for item in metadata:
            label = item["label"]
            class_distribution[label] = class_distribution.get(label, 0) + 1
            durations.append(item.get("duration_seconds", 0.0))

            # Integrity check on video clip
            c_path = item.get("clip_path", "")
            if os.path.exists(c_path):
                cap = cv2.VideoCapture(c_path)
                if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 0:
                    corrupted_count += 1
                    corrupted_files.append(item["clip_filename"])
                cap.release()
            else:
                corrupted_count += 1
                corrupted_files.append(item["clip_filename"])

        duration_stats = {
            "min_sec": round(min(durations), 2) if durations else 0.0,
            "max_sec": round(max(durations), 2) if durations else 0.0,
            "mean_sec": round(sum(durations) / len(durations), 2) if durations else 0.0
        }

        # Check split counts
        split_counts = {"train": 0, "val": 0, "test": 0}
        for s in ["train", "val", "test"]:
            s_dir = os.path.join(self.splits_dir, s)
            if os.path.exists(s_dir):
                count = 0
                for root, _, files in os.walk(s_dir):
                    count += sum(1 for f in files if f.endswith(".mp4"))
                split_counts[s] = count

        return {
            "total_clips": total_clips,
            "class_distribution": class_distribution,
            "duration_stats": duration_stats,
            "corrupted_clips_count": corrupted_count,
            "corrupted_files": corrupted_files,
            "split_counts": split_counts,
            "is_dataset_ready_for_training": total_clips >= 20 and corrupted_count == 0
        }

har_dataset_manager = HARDatasetManager()
