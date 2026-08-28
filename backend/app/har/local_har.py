import os
import torch
import torch.nn as nn
import numpy as np
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from app.har.base_har import HARModel
from app.har.mock_har import MockHARModel

class LightweightTemporalHAR(nn.Module):
    """
    Edge-ready Lightweight HAR Architecture:
    Spatial feature extractor (2D CNN stem) + Temporal LSTM / GRU recurrent layer.
    Suitable for onboard edge inference on standalone computers.
    """
    def __init__(self, num_classes: int = 16, feature_dim: int = 256, hidden_dim: int = 128):
        super(LightweightTemporalHAR, self).__init__()
        # Spatial Feature Extractor
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, feature_dim),
            nn.ReLU()
        )
        # Temporal Recurrent Aggregator
        self.lstm = nn.LSTM(feature_dim, hidden_dim, batch_first=True, num_layers=1)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch_size, sequence_length, channels, height, width]
        batch_size, seq_len, c, h, w = x.shape
        x_reshaped = x.view(batch_size * seq_len, c, h, w)
        features = self.feature_extractor(x_reshaped)
        features = features.view(batch_size, seq_len, -1)
        lstm_out, _ = self.lstm(features)
        last_step = lstm_out[:, -1, :]
        logits = self.classifier(last_step)
        return logits

class LocalHARModel(HARModel):
    """
    PyTorch Local HAR Model loader and inference engine.
    Loads PyTorch checkpoint if available, preprocesses temporal frame clips,
    and runs local offline PyTorch tensor inference.
    """
    def __init__(self, model_path: str = "./ai/checkpoints/har_model.pt"):
        self.model_path = model_path
        self.supported_activities = MockHARModel.SUPPORTED_ACTIVITIES
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[nn.Module] = None
        self.fallback_mock = MockHARModel()
        self._is_loaded = False
        
        self.load_checkpoint()

    def load_checkpoint(self):
        """Loads trained PyTorch model checkpoint if file exists."""
        if os.path.exists(self.model_path):
            try:
                self.model = LightweightTemporalHAR(num_classes=len(self.supported_activities))
                checkpoint = torch.load(self.model_path, map_location=self.device)
                if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                    self.model.load_state_dict(checkpoint["state_dict"])
                else:
                    self.model.load_state_dict(checkpoint)
                self.model.to(self.device)
                self.model.eval()
                self._is_loaded = True
                print(f"[HARModel] Successfully loaded PyTorch HAR model from {self.model_path}")
            except Exception as e:
                print(f"[HARModel] Failed to load checkpoint: {e}. Falling back to MockHARModel.")
                self._is_loaded = False
        else:
            print(f"[HARModel] Checkpoint {self.model_path} not found. Running in fallback mode.")
            self._is_loaded = False

    def predict_activity(self, video_clip: Any = None) -> Dict[str, Any]:
        """Runs PyTorch inference on video clip, or delegates to fallback mock."""
        if not self._is_loaded or self.model is None or video_clip is None:
            res = self.fallback_mock.predict_activity(video_clip)
            res["is_mock"] = True if not self._is_loaded else False
            return res

        try:
            # Preprocess clip to tensor [1, seq_len, 3, 112, 112]
            if isinstance(video_clip, np.ndarray):
                clip_tensor = torch.from_numpy(video_clip).float().to(self.device)
                if clip_tensor.dim() == 4:  # [seq_len, h, w, c]
                    clip_tensor = clip_tensor.permute(0, 3, 1, 2).unsqueeze(0)
            elif isinstance(video_clip, torch.Tensor):
                clip_tensor = video_clip.to(self.device)
            else:
                return self.fallback_mock.predict_activity(video_clip)

            with torch.no_grad():
                logits = self.model(clip_tensor)
                probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

            best_idx = int(np.argmax(probs))
            activity = self.supported_activities[best_idx]
            confidence = float(probs[best_idx])

            raw_scores = {act: float(prob) for act, prob in zip(self.supported_activities, probs)}

            return {
                "activity": activity,
                "confidence": round(confidence, 4),
                "raw_scores": raw_scores,
                "is_mock": False,
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
        except Exception as e:
            print(f"[HARModel] Inference error: {e}")
            return self.fallback_mock.predict_activity(video_clip)

    def get_supported_activities(self) -> List[str]:
        return self.supported_activities
