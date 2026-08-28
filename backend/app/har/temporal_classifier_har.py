import os
import time
import collections
from typing import Dict, Any, List, Optional
import numpy as np
import torch

from app.har.base_har import HARModel
from app.har.feature_extractor import FeatureExtractor
from app.har.synthetic_generator import ACTION_LABELS, ID_TO_ACTION
from app.har.train_temporal_classifier import TemporalInteractionClassifier

class TemporalClassifierHARModel(HARModel):
    """
    Lightweight Experiment-Specific Interaction Recognition Engine.
    Processes live pose keypoints and object tracking features through
    a local 1D-CNN temporal sequence classifier.
    
    Inference latency: < 1.0 ms on CPU.
    """
    def __init__(
        self,
        checkpoint_path: str = "./ai/checkpoints/temporal_har.pt",
        seq_len: int = 30
    ):
        self.checkpoint_path = checkpoint_path
        self.seq_len = seq_len
        self.feature_extractor = FeatureExtractor()
        self.feature_buffer = collections.deque(maxlen=seq_len)
        self.device = torch.device("cpu")

        self.model = TemporalInteractionClassifier(in_features=16, num_classes=len(ACTION_LABELS))
        self.model_loaded = False
        self._load_checkpoint()

    def _load_checkpoint(self):
        if os.path.exists(self.checkpoint_path):
            try:
                ckpt = torch.load(self.checkpoint_path, map_location=self.device)
                self.model.load_state_dict(ckpt["model_state_dict"])
                self.model.eval()
                # Warm-up forward pass for JIT kernel compilation
                dummy = torch.zeros((1, 30, 16), dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    _ = self.model(dummy)
                self.model_loaded = True
                print(f"[TemporalClassifierHAR] Loaded trained checkpoint from '{self.checkpoint_path}'")
            except Exception as e:
                print(f"[TemporalClassifierHAR] Error loading checkpoint: {e}")
                self.model_loaded = False
        else:
            print(f"[TemporalClassifierHAR] Checkpoint '{self.checkpoint_path}' not found.")

    def get_supported_activities(self) -> List[str]:
        return ACTION_LABELS

    def process_features(
        self,
        pose_keypoints: List[Any],
        objects: List[Any]
    ) -> Dict[str, Any]:
        """Extracts features from live perception and updates rolling buffer."""
        feat = self.feature_extractor.extract_features(pose_keypoints, objects)
        self.feature_buffer.append(feat)

        # Run inference
        t0 = time.time()
        
        # Build tensor sequence
        if len(self.feature_buffer) < self.seq_len:
            # Pad with the earliest available feature
            curr = list(self.feature_buffer)
            pad_count = self.seq_len - len(curr)
            padded = [curr[0]] * pad_count + curr
            seq_np = np.array(padded, dtype=np.float32)
        else:
            seq_np = np.array(self.feature_buffer, dtype=np.float32)

        input_tensor = torch.tensor(seq_np).unsqueeze(0).to(self.device) # (1, 30, 16)

        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        latency_ms = (time.time() - t0) * 1000.0

        top_idx = int(np.argmax(probs))
        top_action = ID_TO_ACTION.get(top_idx, "IDLE_STANDBY")
        top_score = float(probs[top_idx])

        # Build candidates ranking
        candidates = []
        for idx, score in enumerate(probs):
            candidates.append({
                "action": ID_TO_ACTION.get(idx, f"CLASS_{idx}"),
                "score": round(float(score), 4)
            })
        candidates.sort(key=lambda x: x["score"], reverse=True)

        return {
            "activity": top_action,
            "confidence": round(top_score, 4),
            "raw_scores": {c["action"]: c["score"] for c in candidates},
            "top_candidates": candidates,
            "mode": "EXPERIMENT_LOCAL",
            "model": "ASTRA Temporal Classifier",
            "training_data": "SYNTHETIC FEATURES",
            "latency_ms": round(latency_ms, 2),
            "is_mock": False,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")
        }

    def predict_activity(self, frame: Any = None) -> Dict[str, Any]:
        """Base HAR fallback (if called directly without perception payload)."""
        # Returns latest evaluated activity
        feat = self.feature_extractor.extract_features([], [])
        self.feature_buffer.append(feat)
        return self.process_features([], [])
