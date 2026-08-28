import threading
import queue
import time
from typing import Optional
from app.core.config import settings

try:
    import pyttsx3
    HAS_PYTTSX3 = True
except ImportError:
    HAS_PYTTSX3 = False

class VoiceAlertService:
    """
    Offline Text-To-Speech (TTS) Voice Guidance Engine using pyttsx3.
    Operates asynchronously via a background worker thread.
    Features robust message deduplication and cooldown throttling
    to prevent repetitive vocal prompts.
    """
    def __init__(self, enable: bool = settings.ENABLE_VOICE_ALERTS, rate: int = settings.VOICE_RATE, cooldown: float = settings.VOICE_COOLDOWN_SEC):
        self.enable = enable
        self.rate = rate
        self.cooldown_seconds = cooldown
        self.queue: queue.Queue = queue.Queue()
        self.last_spoken_message: Optional[str] = None
        self.last_spoken_time: float = 0.0
        self._worker_thread: Optional[threading.Thread] = None
        self._running = False
        self._lock = threading.Lock()

        if self.enable and HAS_PYTTSX3:
            self._start_worker()

    def _start_worker(self):
        self._running = True
        self._worker_thread = threading.Thread(target=self._speech_loop, daemon=True)
        self._worker_thread.start()
        print("[VoiceService] Offline TTS Engine initialized.")

    def _speech_loop(self):
        engine = None
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
            engine.setProperty("volume", 1.0)
        except Exception as e:
            print(f"[VoiceService] Warning: Could not initialize pyttsx3: {e}")
            return

        while self._running:
            try:
                msg = self.queue.get(timeout=0.5)
                if msg and engine:
                    try:
                        engine.say(msg)
                        engine.runAndWait()
                    except Exception as ex:
                        print(f"[VoiceService] Speech execution error: {ex}")
                self.queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[VoiceService] Speech loop error: {e}")

    def speak(self, message: str, force: bool = False):
        """
        Enqueues speech message if enabled and cooldown period has elapsed.
        """
        if not self.enable or not message:
            return

        now = time.time()
        with self._lock:
            # Throttling duplicate or rapid speech prompts
            if not force and message == self.last_spoken_message and (now - self.last_spoken_time) < self.cooldown_seconds:
                return

            self.last_spoken_message = message
            self.last_spoken_time = now
            self.queue.put(message)

    def stop(self):
        self._running = False
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)

voice_service = VoiceAlertService()
