from abc import ABC, abstractmethod
from typing import Dict, Any, List
import numpy as np

class HARModel(ABC):
    """
    Abstract Base Class for Human Activity Recognition (HAR) models.
    All HAR inference models (Mock, PyTorch, ONNX, Lightweight Temporal Transformer, 3D CNN)
    must implement this interface.
    """

    @abstractmethod
    def predict_activity(self, video_clip: Any) -> Dict[str, Any]:
        """
        Accepts a video clip (numpy array of frames, OpenCV frames, or PyTorch Tensor)
        and returns structured prediction:
        {
            "activity": "ACTION_NAME",
            "confidence": float (0.0 to 1.0),
            "raw_scores": Dict[str, float]
        }
        """
        pass

    @abstractmethod
    def get_supported_activities(self) -> List[str]:
        """
        Returns list of activity labels supported by the model.
        """
        pass
