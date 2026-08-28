import os
import json
import cv2
import yaml
import shutil
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

class YOLODatasetManager:
    """
    Local YOLO Experiment Object Dataset Manager.
    Manages frame extraction, YOLO annotation format (.txt [class_id x_center y_center width height]),
    data.yaml generation, and session-isolated train/val/test splits.
    """

    def __init__(self, data_root: str = "./data"):
        self.data_root = data_root
        self.raw_dir = os.path.join(data_root, "raw")
        self.yolo_dataset_dir = os.path.join(data_root, "datasets", "yolo_objects")
        self.extracted_frames_dir = os.path.join(data_root, "processed", "object_frames")
        self.config_file = os.path.join(data_root, "config", "dataset_classes.json")

        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.yolo_dataset_dir, exist_ok=True)
        os.makedirs(self.extracted_frames_dir, exist_ok=True)

    def get_object_classes(self) -> List[str]:
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, "r") as f:
                    data = json.load(f)
                    return data.get("experiment_object_classes", [])
            except Exception:
                pass
        return ["SAMPLE_VIAL", "PIPETTE", "CENTRIFUGE", "VORTEX_MIXER", "ETHANOL_WIPE", "MELFI_FREEZER"]

    def extract_frames_from_video(
        self,
        video_filename: str,
        sampling_interval_sec: float = 1.0,
        output_prefix: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Extracts periodic high-resolution image frames from continuous experiment video for labeling.
        """
        video_path = os.path.join(self.raw_dir, video_filename) if not os.path.isabs(video_filename) else video_filename
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video '{video_filename}' not found.")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video '{video_path}'.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_interval = max(1, int(fps * sampling_interval_sec))
        base_name = output_prefix or os.path.splitext(os.path.basename(video_filename))[0]

        extracted = []
        frame_idx = 0
        saved_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                frame_name = f"{base_name}_frame_{saved_count:05d}.jpg"
                frame_path = os.path.join(self.extracted_frames_dir, frame_name)
                cv2.imwrite(frame_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

                timestamp_sec = round(frame_idx / fps, 2)
                extracted.append({
                    "frame_filename": frame_name,
                    "frame_path": frame_path,
                    "timestamp_sec": timestamp_sec,
                    "source_video": os.path.basename(video_filename)
                })
                saved_count += 1

            frame_idx += 1

        cap.release()
        return extracted

    def generate_yolo_yaml(self, classes: Optional[List[str]] = None) -> str:
        """
        Generates the standard Ultralytics YOLO data.yaml configuration.
        """
        obj_classes = classes or self.get_object_classes()
        yaml_content = {
            "path": os.path.abspath(self.yolo_dataset_dir),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {idx: name for idx, name in enumerate(obj_classes)},
            "nc": len(obj_classes)
        }

        yaml_path = os.path.join(self.yolo_dataset_dir, "data.yaml")
        with open(yaml_path, "w") as f:
            yaml.dump(yaml_content, f, default_flow_style=False)

        return yaml_path

    def get_dataset_stats(self) -> Dict[str, Any]:
        """
        Calculates YOLO object dataset statistics (image counts, label counts per class).
        """
        classes = self.get_object_classes()
        class_counts = {cls_name: 0 for cls_name in classes}
        split_image_counts = {"train": 0, "val": 0, "test": 0}

        for split in ["train", "val", "test"]:
            img_dir = os.path.join(self.yolo_dataset_dir, "images", split)
            lbl_dir = os.path.join(self.yolo_dataset_dir, "labels", split)

            if os.path.exists(img_dir):
                split_image_counts[split] = len([f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))])

            if os.path.exists(lbl_dir):
                for txt_file in os.listdir(lbl_dir):
                    if txt_file.endswith(".txt"):
                        try:
                            with open(os.path.join(lbl_dir, txt_file), "r") as f:
                                for line in f:
                                    parts = line.strip().split()
                                    if parts:
                                        cls_id = int(parts[0])
                                        if 0 <= cls_id < len(classes):
                                            class_counts[classes[cls_id]] += 1
                        except Exception:
                            pass

        total_images = sum(split_image_counts.values())
        total_annotations = sum(class_counts.values())

        return {
            "total_images": total_images,
            "total_annotations": total_annotations,
            "split_image_counts": split_image_counts,
            "class_counts": class_counts,
            "classes": classes,
            "data_yaml_path": os.path.join(self.yolo_dataset_dir, "data.yaml"),
            "is_ready_for_training": total_images >= 30 and total_annotations >= 50
        }

yolo_dataset_manager = YOLODatasetManager()
