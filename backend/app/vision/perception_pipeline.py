import os
import time
import threading
from typing import Dict, Any, List, Optional, Tuple
import cv2
import numpy as np
from app.core.config import settings
from app.schemas.schemas import (
    PerceptionResultSchema,
    BoundingBoxSchema,
    PoseKeypointSchema,
    HandObjectInteractionSchema
)
from app.vision.gemini_detector import GeminiDetector

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

COCO_KEYPOINT_NAMES = [
    "NOSE", "LEFT_EYE", "RIGHT_EYE", "LEFT_EAR", "RIGHT_EAR",
    "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST", "LEFT_HIP", "RIGHT_HIP",
    "LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE"
]

CONF_PERSON = 0.45
CONF_OBJECT = 0.35

class TrackedObject:
    """
    Persistent tracked object state with spatial-temporal smoothing,
    velocity estimation, and stationary detection.
    """
    def __init__(self, track_id: int, label: str, bbox: List[float], confidence: float, timestamp: float, source: str = "MODEL"):
        self.track_id = track_id
        self.label = label
        self.bbox = list(bbox)  # [xmin, ymin, xmax, ymax] normalized
        self.center = [(bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0]
        self.velocity = [0.0, 0.0]  # [vx, vy] normalized / sec
        self.confidence = confidence
        self.source = source
        self.last_seen = timestamp
        self.disappeared_count = 0
        self.is_stationary = True
        self.history: List[Tuple[float, List[float]]] = [(timestamp, list(self.center))]

    def update(self, bbox: List[float], confidence: float, timestamp: float, source: str = "MODEL", alpha: float = 0.70):
        dt = max(0.001, timestamp - self.last_seen)
        new_cx = (bbox[0] + bbox[2]) / 2.0
        new_cy = (bbox[1] + bbox[3]) / 2.0
        
        # Velocity estimation
        raw_vx = (new_cx - self.center[0]) / dt
        raw_vy = (new_cy - self.center[1]) / dt
        self.velocity = [
            round(0.3 * self.velocity[0] + 0.7 * raw_vx, 4),
            round(0.3 * self.velocity[1] + 0.7 * raw_vy, 4)
        ]
        speed = np.sqrt(self.velocity[0]**2 + self.velocity[1]**2)
        self.is_stationary = speed < 0.05

        # Smooth bbox coordinates
        self.bbox = [
            round(alpha * bbox[0] + (1 - alpha) * self.bbox[0], 4),
            round(alpha * bbox[1] + (1 - alpha) * self.bbox[1], 4),
            round(alpha * bbox[2] + (1 - alpha) * self.bbox[2], 4),
            round(alpha * bbox[3] + (1 - alpha) * self.bbox[3], 4),
        ]
        self.center = [(self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0]
        self.confidence = round(0.3 * self.confidence + 0.7 * confidence, 4)
        self.source = source
        self.last_seen = timestamp
        self.disappeared_count = 0

        self.history.append((timestamp, list(self.center)))
        if len(self.history) > 20:
            self.history.pop(0)

    def mark_missed(self):
        self.disappeared_count += 1
        self.velocity = [round(self.velocity[0] * 0.5, 4), round(self.velocity[1] * 0.5, 4)]
        self.is_stationary = True

    def to_schema(self) -> BoundingBoxSchema:
        return BoundingBoxSchema(
            label=self.label.upper(),
            confidence=self.confidence,
            box=self.bbox,
            track_id=self.track_id,
            velocity=self.velocity,
            is_stationary=self.is_stationary,
            center=self.center,
            source=self.source
        )


class CentroidIoUTracker:
    """
    High-accuracy Object Tracker using IoU and Centroid distance association.
    Preserves semantic labels across frames between periodic Gemini updates.
    """
    def __init__(self, max_disappeared_frames: int = 15, iou_threshold: float = 0.20, max_distance: float = 0.25):
        self.next_track_id = 1
        self.tracked_objects: Dict[int, TrackedObject] = {}
        self.max_disappeared_frames = max_disappeared_frames
        self.iou_threshold = iou_threshold
        self.max_distance = max_distance

    @staticmethod
    def compute_iou(boxA: List[float], boxB: List[float]) -> float:
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0.0, xB - xA) * max(0.0, yB - yA)
        boxAArea = max(0.0, boxA[2] - boxA[0]) * max(0.0, boxA[3] - boxA[1])
        boxBArea = max(0.0, boxB[2] - boxB[0]) * max(0.0, boxB[3] - boxB[1])

        denom = boxAArea + boxBArea - interArea
        if denom <= 0:
            return 0.0
        return interArea / denom

    def update(self, raw_detections: List[Dict[str, Any]], timestamp: float) -> List[BoundingBoxSchema]:
        """
        Associates fresh detections with persistent tracks.
        """
        # Deduplicate PERSON detections: keep highest confidence
        person_dets = [d for d in raw_detections if d["label"] == "PERSON" and d["confidence"] >= CONF_PERSON]
        other_dets = [d for d in raw_detections if d["label"] != "PERSON" and d["confidence"] >= CONF_OBJECT]

        detections: List[Dict[str, Any]] = []
        if person_dets:
            best_person = max(person_dets, key=lambda x: x["confidence"])
            detections.append(best_person)
        detections.extend(other_dets)

        # Initial tracks creation
        if len(self.tracked_objects) == 0:
            for det in detections:
                tid = self.next_track_id
                self.next_track_id += 1
                self.tracked_objects[tid] = TrackedObject(
                    track_id=tid,
                    label=det["label"],
                    bbox=det["bbox"],
                    confidence=det["confidence"],
                    timestamp=timestamp,
                    source=det.get("source", "MODEL")
                )
            return [t.to_schema() for t in self.tracked_objects.values()]

        # If detections empty, mark missed
        if len(detections) == 0:
            to_delete = []
            for tid, track in self.tracked_objects.items():
                track.mark_missed()
                if track.disappeared_count > self.max_disappeared_frames:
                    to_delete.append(tid)
            for tid in to_delete:
                del self.tracked_objects[tid]
            return [t.to_schema() for t in self.tracked_objects.values()]

        track_ids = list(self.tracked_objects.keys())
        matched_tracks = set()
        matched_detections = set()

        # Phase 1: Label + IoU Matching
        for d_idx, det in enumerate(detections):
            best_iou = 0.0
            best_tid = None
            for tid in track_ids:
                if tid in matched_tracks:
                    continue
                track = self.tracked_objects[tid]
                # Match same label OR if det is GEMINI replacing a generic label
                if track.label.upper() == det["label"].upper() or det.get("source") == "GEMINI":
                    iou = self.compute_iou(track.bbox, det["bbox"])
                    if iou > best_iou and iou >= self.iou_threshold:
                        best_iou = iou
                        best_tid = tid

            if best_tid is not None:
                # If fresh detection is Gemini, upgrade the track label to Gemini's semantic label
                if det.get("source") == "GEMINI":
                    self.tracked_objects[best_tid].label = det["label"]
                self.tracked_objects[best_tid].update(
                    det["bbox"],
                    det["confidence"],
                    timestamp,
                    source=det.get("source", "MODEL")
                )
                matched_tracks.add(best_tid)
                matched_detections.add(d_idx)

        # Phase 2: Centroid Proximity Matching
        for d_idx, det in enumerate(detections):
            if d_idx in matched_detections:
                continue
            det_cx = (det["bbox"][0] + det["bbox"][2]) / 2.0
            det_cy = (det["bbox"][1] + det["bbox"][3]) / 2.0

            min_dist = float("inf")
            best_tid = None
            for tid in track_ids:
                if tid in matched_tracks:
                    continue
                track = self.tracked_objects[tid]
                if track.label.upper() == det["label"].upper() or det.get("source") == "GEMINI":
                    dist = np.sqrt((track.center[0] - det_cx)**2 + (track.center[1] - det_cy)**2)
                    if dist < min_dist and dist <= self.max_distance:
                        min_dist = dist
                        best_tid = tid

            if best_tid is not None:
                if det.get("source") == "GEMINI":
                    self.tracked_objects[best_tid].label = det["label"]
                self.tracked_objects[best_tid].update(
                    det["bbox"],
                    det["confidence"],
                    timestamp,
                    source=det.get("source", "MODEL")
                )
                matched_tracks.add(best_tid)
                matched_detections.add(d_idx)

        # Phase 3: Spawn new tracks (preserving single-person constraint)
        has_active_person = any(t.label == "PERSON" for t in self.tracked_objects.values())
        for d_idx, det in enumerate(detections):
            if d_idx not in matched_detections:
                if det["label"] == "PERSON" and has_active_person:
                    person_id = next(tid for tid, t in self.tracked_objects.items() if t.label == "PERSON")
                    self.tracked_objects[person_id].update(det["bbox"], det["confidence"], timestamp, source=det.get("source", "MODEL"))
                    continue

                tid = self.next_track_id
                self.next_track_id += 1
                self.tracked_objects[tid] = TrackedObject(
                    track_id=tid,
                    label=det["label"],
                    bbox=det["bbox"],
                    confidence=det["confidence"],
                    timestamp=timestamp,
                    source=det.get("source", "MODEL")
                )
                if det["label"] == "PERSON":
                    has_active_person = True

        # Phase 4: Prune expired tracks
        to_delete = []
        for tid in track_ids:
            if tid not in matched_tracks:
                self.tracked_objects[tid].mark_missed()
                if self.tracked_objects[tid].disappeared_count > self.max_disappeared_frames:
                    to_delete.append(tid)

        for tid in to_delete:
            del self.tracked_objects[tid]

        return [t.to_schema() for t in self.tracked_objects.values()]


class ObjectDetector:
    """Lightweight Local YOLOv8 Object Detector for fast baseline detections."""
    def __init__(self, model_path: str = settings.OBJECT_MODEL_PATH):
        self.model = None
        if HAS_YOLO:
            try:
                self.model = YOLO(model_path)
            except Exception as e:
                print(f"[ObjectDetector] Warning loading YOLO: {e}")

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        if not HAS_YOLO or self.model is None or frame is None or not isinstance(frame, np.ndarray):
            return []

        try:
            h, w = frame.shape[:2]
            if h == 0 or w == 0:
                return []

            results = self.model(frame, verbose=False, conf=0.25, imgsz=480)
            detections: List[Dict[str, Any]] = []

            if results and len(results) > 0 and results[0].boxes is not None:
                for box in results[0].boxes:
                    cls_id = int(box.cls[0].item())
                    raw_label = self.model.names.get(cls_id, f"class_{cls_id}").lower()
                    conf = float(box.conf[0].item())

                    label = None
                    if raw_label in ["person"]:
                        label = "PERSON"
                    elif raw_label in ["book"]:
                        label = "NOTEBOOK"
                    elif raw_label in ["cell phone"]:
                        label = "PHONE"
                    elif raw_label in ["bottle"]:
                        label = "BOTTLE"
                    elif raw_label in ["scissors", "knife", "toothbrush", "remote", "fork", "spoon"]:
                        label = "PEN"

                    if label is not None:
                        xyxy = box.xyxy[0].tolist()
                        detections.append({
                            "label": label,
                            "confidence": round(conf, 4),
                            "bbox": [
                                max(0.0, min(1.0, round(xyxy[0] / w, 4))),
                                max(0.0, min(1.0, round(xyxy[1] / h, 4))),
                                max(0.0, min(1.0, round(xyxy[2] / w, 4))),
                                max(0.0, min(1.0, round(xyxy[3] / h, 4))),
                            ],
                            "source": "YOLO"
                        })
            return detections
        except Exception as e:
            return []


class PoseEstimator:
    """Lightweight YOLOv8-pose estimator."""
    def __init__(self, model_path: str = settings.POSE_MODEL_PATH):
        self.model = None
        if HAS_YOLO:
            try:
                self.model = YOLO(model_path)
            except Exception as e:
                print(f"[PoseEstimator] Warning loading pose model: {e}")

    def estimate_pose(self, frame: np.ndarray) -> Tuple[bool, float, Optional[List[float]], List[PoseKeypointSchema]]:
        if not HAS_YOLO or self.model is None or frame is None or not isinstance(frame, np.ndarray):
            return False, 0.0, None, []

        try:
            h, w = frame.shape[:2]
            if h == 0 or w == 0:
                return False, 0.0, None, []

            results = self.model(frame, verbose=False, conf=0.20, imgsz=480)
            if not results or len(results) == 0:
                return False, 0.0, None, []

            res = results[0]
            boxes = res.boxes
            keypoints = res.keypoints

            if boxes is None or len(boxes) == 0 or keypoints is None:
                return False, 0.0, None, []

            person_conf = float(boxes.conf[0].item()) if len(boxes.conf) > 0 else 0.0
            xyxy = boxes.xyxy[0].tolist() if len(boxes.xyxy) > 0 else [0, 0, w, h]
            person_box = [
                max(0.0, min(1.0, round(xyxy[0] / w, 4))),
                max(0.0, min(1.0, round(xyxy[1] / h, 4))),
                max(0.0, min(1.0, round(xyxy[2] / w, 4))),
                max(0.0, min(1.0, round(xyxy[3] / h, 4))),
            ]

            keypoint_schemas: List[PoseKeypointSchema] = []
            if keypoints.xyn is not None and len(keypoints.xyn) > 0:
                norm_kps = keypoints.xyn[0].tolist()
                conf_kps = keypoints.conf[0].tolist() if keypoints.conf is not None else [1.0] * len(norm_kps)

                for idx, (kp, c) in enumerate(zip(norm_kps, conf_kps)):
                    if idx < len(COCO_KEYPOINT_NAMES) and c > 0.15:
                        keypoint_schemas.append(
                            PoseKeypointSchema(
                                joint=COCO_KEYPOINT_NAMES[idx],
                                x=round(float(kp[0]), 4),
                                y=round(float(kp[1]), 4),
                                visibility=round(float(c), 4)
                            )
                        )

            person_detected = person_conf >= CONF_PERSON or len(keypoint_schemas) >= 3
            return person_detected, round(person_conf, 4), person_box, keypoint_schemas

        except Exception as e:
            return False, 0.0, None, []


class PerceptionPipeline:
    """
    Unified Priority Perception Pipeline:
    - Gemini Vision (Periodic ~1 request/sec for custom objects: NOTEBOOK, PEN, etc.)
    - YOLOv8 Pose (Real-time body keypoints and person box)
    - Local YOLOv8 (Local COCO detections)
    - CentroidIoUTracker (Real-time 30 FPS spatial tracking with priority conflict resolution)
    """
    def __init__(self):
        self.gemini_detector = GeminiDetector(interval_sec=getattr(settings, "GEMINI_INTERVAL_SEC", 0.80))
        self.object_detector = ObjectDetector(settings.OBJECT_MODEL_PATH)
        self.pose_estimator = PoseEstimator(settings.POSE_MODEL_PATH)
        self.tracker = CentroidIoUTracker(max_disappeared_frames=15)

        self._latest_result = PerceptionResultSchema(
            person_detected=False,
            person_confidence=0.0,
            person_box=None,
            objects=[],
            pose_keypoints=[],
            interactions=[],
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
            pose_mode="REAL POSE (YOLOv8-POSE)",
            object_mode="GEMINI VISION + YOLO",
            vision_mode="HYBRID (GEMINI + YOLO)",
            gemini_status=self.gemini_detector.status,
            gemini_latency_ms=0.0,
            gemini_fps=0.0,
            gemini_model="gemini-3.6-flash",
            custom_object_model_loaded=True,
            inference_fps=0.0,
            inference_latency_ms=0.0
        )

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_event = threading.Event()
        self._running = True
        self._worker_thread = threading.Thread(target=self._inference_worker_loop, daemon=True)
        self._worker_thread.start()

    def _inference_worker_loop(self):
        """Continuous local worker loop (~15-20 FPS) fusing Gemini and YOLO."""
        last_time = time.time()
        fps_counter = 0
        current_fps = 0.0

        while self._running:
            try:
                self._frame_event.wait(timeout=0.05)
                self._frame_event.clear()

                frame_to_process = None
                with self._lock:
                    if self._latest_frame is not None:
                        frame_to_process = self._latest_frame.copy()

                if frame_to_process is None:
                    time.sleep(0.005)
                    continue

                t0 = time.time()

                # Supply frame to asynchronous Gemini worker
                self.gemini_detector.supply_frame(frame_to_process)

                # 1. Pose estimation
                person_detected, person_conf, person_box, keypoints = self.pose_estimator.estimate_pose(frame_to_process)

                # 2. Local YOLO detections
                yolo_detections = self.object_detector.detect(frame_to_process)

                # 3. Retrieve latest Gemini Vision detections and stats
                gemini_detections, gemini_stats = self.gemini_detector.get_latest_detections()

                # 4. Priority Merge (GEMINI > YOLO)
                merged_detections = self._merge_priority_detections(gemini_detections, yolo_detections)

                # 5. Persistent tracking at full framerate
                tracked_objects = self.tracker.update(merged_detections, t0)

                # 6. Hand-Object interactions
                interactions = self._compute_interactions(keypoints, tracked_objects)

                latency_ms = round((time.time() - t0) * 1000.0, 1)

                fps_counter += 1
                if time.time() - last_time >= 1.0:
                    current_fps = round(fps_counter / (time.time() - last_time), 1)
                    fps_counter = 0
                    last_time = time.time()

                res = PerceptionResultSchema(
                    person_detected=person_detected,
                    person_confidence=person_conf,
                    person_box=person_box,
                    objects=tracked_objects,
                    pose_keypoints=keypoints,
                    interactions=interactions,
                    timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
                    pose_mode="REAL POSE (YOLOv8-POSE)",
                    object_mode="GEMINI VISION + YOLO",
                    vision_mode="HYBRID (GEMINI + YOLO)" if gemini_stats["status"] == "ACTIVE" else "LOCAL YOLO (GEMINI OFFLINE)",
                    gemini_status=gemini_stats["status"],
                    gemini_latency_ms=gemini_stats["latency_ms"],
                    gemini_fps=gemini_stats["fps"],
                    gemini_model=gemini_stats["model"],
                    custom_object_model_loaded=True,
                    inference_fps=current_fps,
                    inference_latency_ms=latency_ms
                )

                with self._lock:
                    self._latest_result = res

                time.sleep(0.005)

            except Exception as e:
                print(f"[PerceptionPipeline] Worker error: {e}")
                time.sleep(0.02)

    def _merge_priority_detections(
        self,
        gemini_dets: List[Dict[str, Any]],
        yolo_dets: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Merges Gemini and YOLO detections with strict priority:
        Gemini takes top precedence for semantic experiment objects (NOTEBOOK, PEN).
        If Gemini labels an object NOTEBOOK and YOLO labels it PHONE, Gemini wins.
        Person detections from YOLO are preserved unless Gemini also provided a person box.
        """
        merged: List[Dict[str, Any]] = list(gemini_dets)

        for yd in yolo_dets:
            # If YOLO detection is PERSON and Gemini didn't detect person, keep YOLO person
            if yd["label"] == "PERSON":
                has_gemini_person = any(gd["label"] == "PERSON" for gd in gemini_dets)
                if not has_gemini_person:
                    merged.append(yd)
                continue

            # For experiment objects: Check spatial conflict with Gemini objects
            is_conflicted = False
            for gd in gemini_dets:
                if gd["label"] == "PERSON":
                    continue
                iou = CentroidIoUTracker.compute_iou(yd["bbox"], gd["bbox"])
                if iou > 0.20:
                    # Spatial overlap found -> Gemini's semantic label takes precedence
                    is_conflicted = True
                    break

            if not is_conflicted:
                merged.append(yd)

        return merged

    def _compute_interactions(
        self,
        keypoints: List[PoseKeypointSchema],
        objects: List[BoundingBoxSchema]
    ) -> List[HandObjectInteractionSchema]:
        """Calculates deterministic physical interaction features."""
        interactions: List[HandObjectInteractionSchema] = []
        right_wrist = next((kp for kp in keypoints if kp.joint == "RIGHT_WRIST"), None)
        left_wrist = next((kp for kp in keypoints if kp.joint == "LEFT_WRIST"), None)

        for wrist, hand_name in [(right_wrist, "right"), (left_wrist, "left")]:
            if wrist and objects:
                for obj in objects:
                    if obj.label == "PERSON" or obj.label == "DESK":
                        continue
                    obj_cx = (obj.box[0] + obj.box[2]) / 2.0
                    obj_cy = (obj.box[1] + obj.box[3]) / 2.0
                    dist = round(float(np.sqrt((obj_cx - wrist.x)**2 + (obj_cy - wrist.y)**2)), 3)

                    margin = 0.06
                    is_overlapping = (
                        (obj.box[0] - margin) <= wrist.x <= (obj.box[2] + margin) and
                        (obj.box[1] - margin) <= wrist.y <= (obj.box[3] + margin)
                    )
                    is_contact = dist < 0.16 or is_overlapping

                    if dist < 0.45 or is_contact:
                        interactions.append(
                            HandObjectInteractionSchema(
                                hand=hand_name,
                                interacting_with=obj.label,
                                distance=dist,
                                is_contact=is_contact,
                                is_overlapping=is_overlapping
                            )
                        )
        return interactions

    def process_frame(self, frame: Optional[np.ndarray] = None) -> PerceptionResultSchema:
        """Supplies frame to background worker and returns latest perception."""
        if frame is not None:
            with self._lock:
                self._latest_frame = frame
            self._frame_event.set()

        with self._lock:
            return self._latest_result

    def stop(self):
        self._running = False
        self._frame_event.set()
        self.gemini_detector.stop()
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)
