import cv2
import time
import threading
import numpy as np
from typing import Optional, Tuple

class CameraManager:
    """
    Dedicated Background Video & Camera Capture Engine.
    Runs a continuous capture worker thread at native 30 FPS,
    decoupled from AI perception and HTTP streaming loops.
    Guarantees non-blocking, sub-millisecond frame access.
    """

    def __init__(self, source: str = "0"):
        self.source = source
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_active = False
        self.computed_fps = 30.0
        self.is_prerecorded = False
        
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        
        self._running = False
        self._capture_thread: Optional[threading.Thread] = None

        self.initialize_source(source)

    def initialize_source(self, source: str):
        """Initializes OpenCV video capture source and starts background reader thread."""
        with self._lock:
            self.source = source
            self._stop_thread()

            src_val = int(source) if source.isdigit() else source
            self.is_prerecorded = isinstance(src_val, str) and not source.startswith("rtsp://")

            try:
                if isinstance(src_val, int):
                    # On Windows, DirectShow backend provides fast, stable webcam frame access
                    self.cap = cv2.VideoCapture(src_val, cv2.CAP_DSHOW)
                    if not self.cap or not self.cap.isOpened():
                        self.cap = cv2.VideoCapture(src_val)
                    if self.cap and self.cap.isOpened():
                        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                        self.cap.set(cv2.CAP_PROP_FPS, 30)
                        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                else:
                    self.cap = cv2.VideoCapture(src_val)

                if self.cap and self.cap.isOpened():
                    ret, frame = self.cap.read()
                    if ret and frame is not None:
                        self.is_active = True
                        self._latest_frame = frame
                        ret_enc, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                        if ret_enc:
                            self._latest_jpeg = buf.tobytes()
                        print(f"[CameraManager] Opened video source '{source}' ({frame.shape[1]}x{frame.shape[0]})")
                    else:
                        self.is_active = False
                        self._latest_frame = None
                        self._latest_jpeg = None
                else:
                    self.is_active = False
                    self._latest_frame = None
                    self._latest_jpeg = None
            except Exception as e:
                self.is_active = False
                self._latest_frame = None
                self._latest_jpeg = None
                print(f"[CameraManager] Error initializing video source '{source}': {e}")

            if self.is_active:
                self._start_thread()

    def _start_thread(self):
        self._running = True
        self._capture_thread = threading.Thread(target=self._capture_worker, daemon=True)
        self._capture_thread.start()

    def _stop_thread(self):
        self._running = False
        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=1.0)
        self._capture_thread = None
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

    def _capture_worker(self):
        """Dedicated high-speed frame reader loop."""
        last_time = time.time()
        fps_counter = 0

        while self._running:
            try:
                if self.cap and self.cap.isOpened():
                    ret, frame = self.cap.read()
                    if ret and frame is not None:
                        now = time.time()
                        fps_counter += 1
                        if now - last_time >= 1.0:
                            self.computed_fps = round(fps_counter / (now - last_time), 1)
                            fps_counter = 0
                            last_time = now

                        # Encode JPEG for MJPEG stream
                        ret_enc, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                        jpeg_bytes = buf.tobytes() if ret_enc else None

                        with self._lock:
                            self._latest_frame = frame
                            if jpeg_bytes:
                                self._latest_jpeg = jpeg_bytes
                            self.is_active = True

                        time.sleep(0.005)  # Yield briefly
                    else:
                        if self.is_prerecorded and self.cap:
                            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        else:
                            time.sleep(0.05)
                else:
                    time.sleep(0.1)
            except Exception as e:
                print(f"[CameraManager] Capture error: {e}")
                time.sleep(0.05)

    def get_frame(self) -> Tuple[bool, Optional[np.ndarray], float]:
        """
        Instant thread-safe getter for current camera frame.
        Takes <0.01ms (never blocks on hardware).
        """
        with self._lock:
            if self.is_active and self._latest_frame is not None:
                return True, self._latest_frame.copy(), self.computed_fps
            return False, None, 0.0

    def get_latest_jpeg(self) -> Optional[bytes]:
        """Instant getter for MJPEG HTTP video stream."""
        with self._lock:
            return self._latest_jpeg

    def release(self):
        with self._lock:
            self._stop_thread()
            self.is_active = False
            self._latest_frame = None
            self._latest_jpeg = None
