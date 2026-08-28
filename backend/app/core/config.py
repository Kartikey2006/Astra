import os
from typing import Optional, List
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "ASTRA - BAS Experiment Assistant"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api"
    
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    DEBUG: bool = True
    
    # Storage
    DATABASE_URL: str = "sqlite:///./data/astra.db"
    LOG_DIR: str = "./data/logs"
    VIDEO_DIR: str = "./data/videos"
    REPORT_DIR: str = "./data/reports"
    BOOTSTRAP_DIR: str = "./data/bootstrap"
    EXPERIMENTS_DIR: str = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../experiments")) if os.path.exists(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../experiments"))) else "./experiments"
    
    # HAR / Perception Model
    HAR_MODEL_TYPE: str = "temporal_interaction"  # 'temporal_interaction', 'temporal_classifier', 'zero_shot', 'mock', 'local'
    HAR_MODEL_PATH: str = "./ai/checkpoints/temporal_har.pt"
    
    # Vision & Object Detection
    VISION_MODE: str = "HYBRID"  # 'GEMINI', 'LOCAL_YOLO', 'HYBRID'
    ENABLE_GEMINI: bool = True
    GEMINI_MODEL: str = "gemini-2.5-flash"
    GEMINI_FALLBACK_MODEL: str = "gemini-1.5-flash"
    GEMINI_INTERVAL_SEC: float = 0.75  # ~1.3 FPS Gemini calls
    GEMINI_API_KEY: Optional[str] = os.environ.get("GEMINI_API_KEY", "")

    OBJECT_MODEL_PATH: str = "yolov8n.pt"
    POSE_MODEL_PATH: str = "yolov8n-pose.pt"
    OPEN_VOCAB_CLASSES: List[str] = [
        "person",
        "notebook",
        "pen",
        "bottle",
        "box",
        "container",
        "cup",
        "phone"
    ]
    
    # Decoupled Inference
    INFERENCE_INTERVAL_SEC: float = 0.08  # ~12 FPS local inference
    CONFIDENCE_THRESHOLD: float = 0.35
    CONFIRMATION_FRAMES: int = 4
    
    # Camera
    DEFAULT_CAMERA_SOURCE: str = "0"
    STREAM_FPS: int = 30
    
    # Voice
    ENABLE_VOICE_ALERTS: bool = True
    VOICE_RATE: int = 150
    VOICE_COOLDOWN_SEC: float = 4.0

    class Config:
        env_file = ".env"
        extra = "allow"

settings = Settings()

# Ensure directories exist
os.makedirs(settings.LOG_DIR, exist_ok=True)
os.makedirs(settings.VIDEO_DIR, exist_ok=True)
os.makedirs(settings.REPORT_DIR, exist_ok=True)
os.makedirs(settings.BOOTSTRAP_DIR, exist_ok=True)
os.makedirs(settings.EXPERIMENTS_DIR, exist_ok=True)
