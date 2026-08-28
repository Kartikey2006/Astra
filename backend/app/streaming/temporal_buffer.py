import time
import threading
import numpy as np
import cv2
from PIL import Image
from typing import List, Optional, Tuple
from collections import deque

class RollingTemporalBuffer:
    """
    Thread-safe rolling temporal video frame buffer.
    Continuously buffers camera frames with timestamps and provides uniform
    temporal sampling across a configurable sliding time window (e.g. 2.0 to 4.0s).
    """

    def __init__(self, max_duration_sec: float = 4.0, max_frames: int = 120):
        self.max_duration_sec = max_duration_sec
        self.max_frames = max_frames
        self._buffer = deque(maxlen=max_frames)
        self._lock = threading.Lock()

    def add_frame(self, frame: np.ndarray, timestamp: Optional[float] = None):
        """Adds a new BGR camera frame with optional timestamp."""
        if frame is None:
            return
        ts = timestamp if timestamp is not None else time.time()
        # Store a lightweight copy/resized if needed
        with self._lock:
            self._buffer.append((ts, frame.copy()))

    def get_sampled_frames(self, num_frames: int = 32, window_sec: Optional[float] = None, target_size: Optional[Tuple[int, int]] = (224, 224)) -> List[Image.Image]:
        """
        Samples `num_frames` uniformly across the temporal window.
        Returns a list of RGB PIL Images ready for transformer processors.
        """
        win_duration = window_sec if window_sec is not None else self.max_duration_sec
        now = time.time()
        cutoff_time = now - win_duration

        with self._lock:
            if not self._buffer:
                return []
            
            # Filter frames within window
            recent_frames = [f for ts, f in self._buffer if ts >= cutoff_time]
            if not recent_frames:
                # If buffer is younger than window, take all available
                recent_frames = [f for ts, f in self._buffer]

        if not recent_frames:
            return []

        total_avail = len(recent_frames)
        if total_avail == 0:
            return []

        # Uniformly sample indices
        if total_avail >= num_frames:
            indices = np.linspace(0, total_avail - 1, num_frames, dtype=int)
        else:
            # Repeat / pad if not enough frames yet
            indices = np.linspace(0, total_avail - 1, num_frames, dtype=int)

        sampled_pil_images: List[Image.Image] = []
        for idx in indices:
            raw_bgr = recent_frames[idx]
            if target_size:
                resized_bgr = cv2.resize(raw_bgr, target_size)
            else:
                resized_bgr = raw_bgr
            rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
            sampled_pil_images.append(Image.fromarray(rgb))

        return sampled_pil_images

    def size(self) -> int:
        with self._lock:
            return len(self._buffer)

    def clear(self):
        with self._lock:
            self._buffer.clear()
