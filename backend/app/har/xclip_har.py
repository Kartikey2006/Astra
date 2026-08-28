import time
import threading
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Tuple
from collections import deque, Counter
import torch
import numpy as np
from PIL import Image
from transformers import AutoProcessor, AutoModel

from app.har.base_har import HARModel
from app.streaming.temporal_buffer import RollingTemporalBuffer

DEFAULT_ACTION_PROMPTS: Dict[str, List[str]] = {
    # Notebook Experiment Actions
    "OPEN_NOTEBOOK": [
        "A person opening a notebook",
        "A person opening a book on a table"
    ],
    "PICK_UP_PEN": [
        "A person picking up a pen",
        "A person holding a pen in hand"
    ],
    "WRITE_IN_NOTEBOOK": [
        "A person writing in a notebook",
        "A person handwriting with a pen on paper"
    ],
    "PUT_DOWN_PEN": [
        "A person putting down a pen",
        "A person placing a pen on a table"
    ],
    "CLOSE_NOTEBOOK": [
        "A person closing a notebook",
        "A person closing a book"
    ],
    # Bio-Astronautics Baseline Actions
    "STERILIZE_SURFACE": [
        "A person sterilizing a surface with a wipe",
        "A person cleaning a table with disinfectant wipe"
    ],
    "INSPECT_CONTAINER": [
        "A person visually inspecting a sample tube",
        "A person checking a vial label"
    ],
    "PIPETTE_LIQUID": [
        "A person using a pipette to transfer liquid",
        "A person dispensing reagent into a tube"
    ],
    "VORTEX_SAMPLE": [
        "A person vortex mixing a test tube",
        "A person shaking a sample tube on a vortex mixer"
    ],
    "PLACE_IN_CENTRIFUGE": [
        "A person placing a tube into a centrifuge",
        "A person loading rotor of centrifuge"
    ],
    "CLOSE_LID": [
        "A person closing the centrifuge lid",
        "A person latching a chamber door"
    ],
    "STORE_FREEZER": [
        "A person placing a sample in cryogenic freezer",
        "A person transferring vial into cold storage"
    ],
    "IDLE_STANDBY": [
        "A person standing idle waiting",
        "An empty workspace with hands resting"
    ]
}

class XCLIPHARModel(HARModel):
    """
    Zero-Shot Human Activity Recognition engine using pretrained Microsoft X-CLIP
    (microsoft/xclip-base-patch16-zero-shot).
    
    Features:
    - Zero-shot classification with natural-language text prompts
    - Multi-template prompt averaging
    - Rolling temporal buffer sampling (e.g., 32 frames over 2-4s)
    - Temporal stability / smoothing filter (sliding window majority vote)
    - Non-blocking asynchronous inference worker
    - Honest probability / similarity scoring without fake metrics
    """

    def __init__(
        self,
        model_name: str = "microsoft/xclip-base-patch16-zero-shot",
        num_frames: int = 32,
        smoothing_window: int = 3,
        action_prompts: Optional[Dict[str, List[str]]] = None
    ):
        self.model_name = model_name
        self.num_frames = num_frames
        self.smoothing_window = smoothing_window
        self.action_prompts = action_prompts or DEFAULT_ACTION_PROMPTS
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor: Optional[AutoProcessor] = None
        self.model: Optional[AutoModel] = None
        self._is_loaded = False
        self._load_lock = threading.Lock()
        
        # Temporal Smoothing History
        self._history = deque(maxlen=self.smoothing_window)
        self._current_stable_action = "IDLE_STANDBY"
        
        # Async Inference State & Cache
        self._latest_prediction: Dict[str, Any] = {
            "activity": "IDLE_STANDBY",
            "confidence": 0.0,
            "raw_scores": {k: 0.0 for k in self.action_prompts.keys()},
            "top_candidates": [{"action": k, "score": 0.0} for k in list(self.action_prompts.keys())[:3]],
            "mode": "ZERO_SHOT_HAR",
            "model": "X-CLIP",
            "is_mock": False,
            "training_data": "NONE",
            "latency_ms": 0.0,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        self._pred_lock = threading.Lock()
        
        # Background inference worker controls
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._temporal_buffer: Optional[RollingTemporalBuffer] = None

        # Load weights
        self._load_model()

    def _load_model(self):
        """Loads Hugging Face X-CLIP weights locally."""
        try:
            print(f"[XCLIPHAR] Initializing X-CLIP from '{self.model_name}' on {self.device}...")
            t0 = time.time()
            self.processor = AutoProcessor.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
            self.model.eval()
            self._is_loaded = True
            load_sec = time.time() - t0
            print(f"[XCLIPHAR] X-CLIP loaded successfully in {load_sec:.2f}s.")
        except Exception as e:
            print(f"[XCLIPHAR Error] Could not load X-CLIP model: {e}")
            self._is_loaded = False

    def set_action_prompts(self, action_prompts: Dict[str, List[str]]):
        """Allows dynamically configuring target actions and prompt templates."""
        with self._load_lock:
            self.action_prompts = action_prompts
            self._history.clear()

    def attach_temporal_buffer(self, temporal_buffer: RollingTemporalBuffer):
        """Binds the rolling camera video buffer."""
        self._temporal_buffer = temporal_buffer

    def start_async_inference(self, interval_sec: float = 0.5):
        """Starts background periodic X-CLIP inference loop."""
        if self._worker_thread and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._async_inference_worker,
            args=(interval_sec,),
            daemon=True,
            name="XCLIPInferenceWorker"
        )
        self._worker_thread.start()
        print(f"[XCLIPHAR] Background inference worker started (Interval: {interval_sec}s).")

    def stop_async_inference(self):
        """Stops background inference loop."""
        self._stop_event.set()
        if self._worker_thread:
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None

    def _async_inference_worker(self, interval_sec: float):
        """Background thread running periodic X-CLIP inferences without blocking streaming."""
        while not self._stop_event.is_set():
            try:
                if self._temporal_buffer and self._is_loaded:
                    # Sample frames from rolling buffer
                    sampled_frames = self._temporal_buffer.get_sampled_frames(
                        num_frames=self.num_frames,
                        target_size=(224, 224)
                    )
                    if len(sampled_frames) == self.num_frames:
                        self._run_inference_on_frames(sampled_frames)
                time.sleep(interval_sec)
            except Exception as e:
                print(f"[XCLIPHAR Worker Error] {e}")
                time.sleep(0.5)

    def _run_inference_on_frames(self, frames: List[Image.Image]) -> Dict[str, Any]:
        """Internal synchronous inference execution on PIL video clip."""
        if not self._is_loaded or self.model is None or self.processor is None:
            return self._latest_prediction

        t_start = time.time()
        
        # Flatten prompts
        action_keys = list(self.action_prompts.keys())
        all_prompts: List[str] = []
        prompt_to_action: List[str] = []
        for act_key, prompts in self.action_prompts.items():
            for p in prompts:
                all_prompts.append(p)
                prompt_to_action.append(act_key)

        # Ensure exactly 32 frames for X-CLIP video transformer
        if len(frames) != 32 and len(frames) > 0:
            indices = np.linspace(0, len(frames) - 1, 32, dtype=int)
            frames = [frames[i] for i in indices]

        video_input = [frames]

        inputs = self.processor(
            text=all_prompts,
            videos=video_input,
            return_tensors="pt",
            padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits_per_video = outputs.logits_per_video # shape [1, num_prompts]
            probs = logits_per_video.softmax(dim=-1).squeeze(0).cpu().numpy()

        latency_ms = (time.time() - t_start) * 1000.0

        # Aggregate across templates
        action_scores: Dict[str, float] = {act: 0.0 for act in action_keys}
        action_counts: Dict[str, int] = {act: 0 for act in action_keys}

        for score, act_key in zip(probs, prompt_to_action):
            action_scores[act_key] += float(score)
            action_counts[act_key] += 1

        for act_key in action_keys:
            if action_counts[act_key] > 0:
                action_scores[act_key] /= action_counts[act_key]

        total_score = sum(action_scores.values())
        if total_score > 0:
            action_scores = {k: v / total_score for k, v in action_scores.items()}

        # Sort ranked candidates
        ranked = sorted(action_scores.items(), key=lambda x: x[1], reverse=True)
        raw_top_action, raw_top_score = ranked[0]

        # Temporal Stability Smoothing (Sliding window majority voting + hysteresis)
        self._history.append(raw_top_action)
        counts = Counter(self._history)
        most_common_action, most_common_count = counts.most_common(1)[0]
        
        # Only switch accepted activity if it appears consistently (e.g. >= 2 times in window of 3)
        if most_common_count >= max(2, self.smoothing_window // 2 + 1):
            self._current_stable_action = most_common_action

        smoothed_action = self._current_stable_action
        smoothed_score = action_scores.get(smoothed_action, raw_top_score)

        top_candidates = [
            {"action": act, "score": round(float(sc), 4)}
            for act, sc in ranked[:5]
        ]

        result = {
            "activity": smoothed_action,
            "confidence": round(float(smoothed_score), 4),
            "raw_scores": {k: round(float(v), 4) for k, v in action_scores.items()},
            "top_candidates": top_candidates,
            "mode": "ZERO_SHOT_HAR",
            "model": "X-CLIP",
            "is_mock": False,
            "training_data": "NONE",
            "latency_ms": round(latency_ms, 1),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

        with self._pred_lock:
            self._latest_prediction = result

        return result

    def predict_activity(self, video_clip: Any = None) -> Dict[str, Any]:
        """
        Returns the latest cached prediction result instantaneously (0.0ms),
        or runs synchronous inference if given a direct list of PIL Images.
        """
        if isinstance(video_clip, list) and len(video_clip) > 0 and isinstance(video_clip[0], Image.Image):
            return self._run_inference_on_frames(video_clip)

        with self._pred_lock:
            return dict(self._latest_prediction)

    def get_supported_activities(self) -> List[str]:
        return list(self.action_prompts.keys())
