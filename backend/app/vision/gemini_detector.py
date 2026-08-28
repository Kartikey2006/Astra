import os
import json
import time
import threading
from typing import List, Dict, Any, Optional, Tuple
import cv2
import numpy as np
from PIL import Image
from dotenv import load_dotenv

from app.core.config import settings

load_dotenv()

try:
    from google import genai
    from google.genai import types
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

GEMINI_DETECTION_PROMPT = """You are the visual perception module of ASTRA, an offline experiment-monitoring assistant.
Analyze the supplied camera frame.
This is a real workstation experiment.
Detect only objects that are actually visible in the image.

Priority objects:
1. notebook
2. pen
3. person's hands
4. person
5. phone
6. desk/table

For every detected object return:
- label: lowercase string (e.g. 'notebook', 'pen', 'person', 'left_hand', 'right_hand', 'phone', 'desk')
- confidence: float between 0.0 and 1.0
- box_2d: [ymin, xmin, ymax, xmax] as integers from 0 to 1000

IMPORTANT RULES:
- Never invent an object.
- Never assume an object exists because the experiment expects it.
- If a notebook is visible, label it exactly 'notebook'.
- If a pen is visible, label it exactly 'pen'.
- Do not label a notebook as phone, tablet, laptop, or book unless the visual evidence clearly supports that classification.
- Do not label a phone as notebook.
- If an object is partially occluded, still detect it if enough visual evidence exists, but lower confidence.
- Ignore irrelevant background objects whenever possible.

Return ONLY valid JSON matching this schema:
{
  "objects": [
    {
      "label": "notebook",
      "confidence": 0.95,
      "box_2d": [ymin, xmin, ymax, xmax]
    }
  ]
}
"""

class GeminiDetector:
    """
    Decoupled Asynchronous Gemini Vision Object Detector.
    Runs periodic Google Gemini Vision API calls (every ~0.8-1.0s) in a background thread,
    without stalling the 30 FPS camera capture or local tracker.
    """
    def __init__(self, api_key: Optional[str] = None, interval_sec: float = 0.80):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or getattr(settings, "GEMINI_API_KEY", None)
        self.interval_sec = interval_sec
        self.client: Optional[Any] = None
        self.model_name: str = "gemini-3.6-flash"
        self.fallback_model: str = "gemini-flash-latest"

        self.status: str = "UNCONFIGURED"  # 'ACTIVE', 'ERROR', 'UNCONFIGURED', 'UNAVAILABLE'
        self.error_message: Optional[str] = None
        self.latency_ms: float = 0.0
        self.computed_fps: float = 0.0
        self.last_detection_time: float = 0.0

        self.latest_detections: List[Dict[str, Any]] = []

        self._lock = threading.Lock()
        self._latest_frame_bgr: Optional[np.ndarray] = None
        self._running = True
        self._worker_thread: Optional[threading.Thread] = None

        self._initialize_client()
        self._start_worker()

    def _initialize_client(self):
        if not HAS_GENAI:
            self.status = "UNAVAILABLE"
            self.error_message = "google-genai SDK not installed"
            print(f"[GeminiDetector] {self.error_message}")
            return

        if not self.api_key or len(self.api_key.strip()) < 10:
            self.status = "UNCONFIGURED"
            self.error_message = "GEMINI_API_KEY environment variable not configured"
            print(f"[GeminiDetector] {self.error_message}")
            return

        try:
            self.client = genai.Client(api_key=self.api_key.strip())
            self.status = "ACTIVE"
            self.error_message = None
            print(f"[GeminiDetector] Client successfully initialized with model '{self.model_name}'.")
        except Exception as e:
            self.status = "ERROR"
            self.error_message = str(e)
            print(f"[GeminiDetector] Client initialization error: {e}")

    def _start_worker(self):
        if self.status == "ACTIVE":
            self._worker_thread = threading.Thread(target=self._gemini_worker_loop, daemon=True)
            self._worker_thread.start()

    def supply_frame(self, frame_bgr: np.ndarray):
        """Passes latest live camera frame to background worker."""
        if frame_bgr is not None:
            with self._lock:
                self._latest_frame_bgr = frame_bgr

    def _gemini_worker_loop(self):
        """Dedicated background loop making periodic Gemini API requests."""
        fps_counter = 0
        last_fps_calc = time.time()

        while self._running:
            try:
                frame_to_process = None
                with self._lock:
                    if self._latest_frame_bgr is not None:
                        frame_to_process = self._latest_frame_bgr.copy()

                if frame_to_process is None or self.client is None:
                    time.sleep(0.1)
                    continue

                # Prepare image for Gemini (resize to 640p for optimal network speed)
                h, w = frame_to_process.shape[:2]
                scale = 640.0 / max(h, w)
                if scale < 1.0:
                    small = cv2.resize(frame_to_process, (int(w * scale), int(h * scale)))
                else:
                    small = frame_to_process

                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)

                t0 = time.time()
                try:
                    response = self.client.models.generate_content(
                        model=self.model_name,
                        contents=[pil_img, GEMINI_DETECTION_PROMPT],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            temperature=0.1
                        )
                    )
                    latency = (time.time() - t0) * 1000.0
                    parsed_objects = self._parse_gemini_json(response.text)

                    with self._lock:
                        self.latest_detections = parsed_objects
                        self.latency_ms = round(latency, 1)
                        self.last_detection_time = time.time()
                        self.status = "ACTIVE"
                        self.error_message = None

                    fps_counter += 1
                    now = time.time()
                    if now - last_fps_calc >= 2.0:
                        self.computed_fps = round(fps_counter / (now - last_fps_calc), 1)
                        fps_counter = 0
                        last_fps_calc = now

                except Exception as api_err:
                    err_str = str(api_err)
                    print(f"[GeminiDetector] API error: {err_str}")
                    with self._lock:
                        self.status = "ERROR"
                        self.error_message = err_str[:120]

                # Maintain target interval between API requests
                time.sleep(self.interval_sec)

            except Exception as loop_err:
                print(f"[GeminiDetector] Loop error: {loop_err}")
                time.sleep(1.0)

    def _parse_gemini_json(self, raw_text: str) -> List[Dict[str, Any]]:
        """Parses structured JSON from Gemini into standardized detections."""
        if not raw_text:
            return []

        clean_text = raw_text.strip()
        if clean_text.startswith("```json"):
            clean_text = clean_text[7:]
        if clean_text.startswith("```"):
            clean_text = clean_text[3:]
        if clean_text.endswith("```"):
            clean_text = clean_text[:-3]
        clean_text = clean_text.strip()

        try:
            data = json.loads(clean_text)
            objs = data.get("objects", [])
            results = []

            for item in objs:
                raw_label = str(item.get("label", "")).strip().lower()
                conf = float(item.get("confidence", 0.85))
                box_2d = item.get("box_2d", [])

                if len(box_2d) != 4:
                    continue

                ymin, xmin, ymax, xmax = box_2d
                # Normalize 0..1000 integer coords to 0.0..1.0
                ymin_norm = max(0.0, min(1.0, round(ymin / 1000.0, 4)))
                xmin_norm = max(0.0, min(1.0, round(xmin / 1000.0, 4)))
                ymax_norm = max(0.0, min(1.0, round(ymax / 1000.0, 4)))
                xmax_norm = max(0.0, min(1.0, round(xmax / 1000.0, 4)))

                # Map label to standard upper-case taxonomy
                label = "OBJECT"
                if "notebook" in raw_label or "book" in raw_label or "journal" in raw_label:
                    label = "NOTEBOOK"
                elif "pen" in raw_label or "pencil" in raw_label or "marker" in raw_label:
                    label = "PEN"
                elif "hand" in raw_label:
                    label = "HAND"
                elif "person" in raw_label or "human" in raw_label or "astronaut" in raw_label:
                    label = "PERSON"
                elif "phone" in raw_label or "mobile" in raw_label:
                    label = "PHONE"
                elif "desk" in raw_label or "table" in raw_label or "surface" in raw_label:
                    label = "DESK"
                elif "bottle" in raw_label or "cup" in raw_label:
                    label = "CONTAINER"
                else:
                    label = raw_label.upper()

                # Ignore general desk background bounding box to prevent cluttering
                if label == "DESK" and (xmax_norm - xmin_norm > 0.85 and ymax_norm - ymin_norm > 0.85):
                    continue

                results.append({
                    "label": label,
                    "confidence": round(conf, 4),
                    "bbox": [xmin_norm, ymin_norm, xmax_norm, ymax_norm],
                    "source": "GEMINI"
                })

            return results

        except Exception as json_err:
            print(f"[GeminiDetector] JSON parse error: {json_err} on text: {raw_text[:100]}")
            return []

    def get_latest_detections(self) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Returns the most recent Gemini detections and telemetry stats."""
        with self._lock:
            stats = {
                "status": self.status,
                "latency_ms": self.latency_ms,
                "fps": self.computed_fps,
                "model": self.model_name,
                "last_seen_sec": round(time.time() - self.last_detection_time, 2) if self.last_detection_time > 0 else None,
                "error": self.error_message
            }
            # If detections are older than 3 seconds without update, expire them
            if self.last_detection_time > 0 and (time.time() - self.last_detection_time) > 3.5:
                return [], stats
            return list(self.latest_detections), stats

    def stop(self):
        self._running = False
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)
