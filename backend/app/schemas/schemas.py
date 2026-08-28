from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Dict, Any
from datetime import datetime, timezone

class ExperimentStepSchema(BaseModel):
    id: int
    name: str
    description: str
    expected_actions: List[str]
    duration_seconds: Optional[int] = 15
    required_objects: Optional[List[str]] = []

class ExperimentSchema(BaseModel):
    experiment_id: str
    name: str
    description: str
    version: str
    author: Optional[str] = "BAS Mission Operations"
    steps: List[ExperimentStepSchema]

class HARPredictionSchema(BaseModel):
    activity: str
    confidence: float
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    raw_scores: Optional[Dict[str, float]] = None
    top_candidates: Optional[List[Dict[str, Any]]] = None
    mode: str = "TEMPORAL_INTERACTION"
    model: str = "TEMPORAL INTERACTION ENGINE"
    training_data: str = "DETERMINISTIC GEOMETRY + TRACKING"
    latency_ms: Optional[float] = 0.0
    is_mock: bool = False
    interaction_stage: Optional[str] = "STANDBY"
    stage_matches: Optional[int] = 0

    @field_validator("timestamp", mode="before")
    @classmethod
    def validate_timestamp(cls, v: Any) -> str:
        if isinstance(v, (int, float)):
            return datetime.fromtimestamp(v, tz=timezone.utc).isoformat()
        return str(v)

class BoundingBoxSchema(BaseModel):
    label: str
    confidence: float
    box: List[float]  # [x_min, y_min, x_max, y_max] normalized 0-1
    track_id: Optional[int] = None
    velocity: Optional[List[float]] = None  # [vx, vy] normalized per sec
    is_stationary: Optional[bool] = True
    center: Optional[List[float]] = None  # [cx, cy] normalized
    source: str = "MODEL"  # 'GEMINI', 'YOLO', 'TRACKER'

class PoseKeypointSchema(BaseModel):
    joint: str
    x: float
    y: float
    visibility: float

class HandObjectInteractionSchema(BaseModel):
    hand: str  # 'left' or 'right'
    interacting_with: Optional[str] = None
    distance: float = 0.0
    relative_velocity: Optional[float] = 0.0
    is_contact: bool = False
    is_overlapping: bool = False

class PerceptionResultSchema(BaseModel):
    person_detected: bool
    person_confidence: float = 0.0
    person_box: Optional[List[float]] = None
    objects: List[BoundingBoxSchema]
    pose_keypoints: List[PoseKeypointSchema]
    interactions: List[HandObjectInteractionSchema]
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    pose_mode: str = "REAL POSE (YOLOv8-POSE)"
    object_mode: str = "GEMINI VISION + YOLO"
    vision_mode: str = "HYBRID (GEMINI + YOLO)"
    gemini_status: str = "ACTIVE"
    gemini_latency_ms: float = 0.0
    gemini_fps: float = 0.0
    gemini_model: Optional[str] = "gemini-3.6-flash"
    custom_object_model_loaded: bool = True
    inference_fps: float = 0.0
    inference_latency_ms: float = 0.0

class SequenceValidationStateSchema(BaseModel):
    status: str  # 'INITIALIZED', 'IN_PROGRESS', 'CORRECT_ACTION', 'OUT_OF_SEQUENCE', 'STEP_SKIPPED', 'COMPLETED', 'PAUSED'
    current_step_id: int
    total_steps: int
    current_step_name: str
    expected_actions: List[str]
    detected_action: str
    confidence: float
    alert_triggered: bool
    alert_message: str
    guidance: str
    completion_percentage: float
    consecutive_matches: int
    last_confirmed_event: Optional[str] = None

class SystemTelemetrySchema(BaseModel):
    experiment_id: str
    fps: float
    inference_fps: float = 0.0
    latency_ms: float
    sequence_state: SequenceValidationStateSchema
    prediction: HARPredictionSchema
    perception: PerceptionResultSchema
    camera_active: bool
    mock_mode: bool = False
    cloud_verification_active: bool = False
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

class EventLogEntrySchema(BaseModel):
    timestamp: str
    experiment_id: str
    step_id: int
    step_name: str
    expected_actions: List[str]
    detected_activity: str
    confidence: float
    status: str
    alert: Optional[str] = None

class CameraConfigSchema(BaseModel):
    source: str  # '0', path, or rtsp URL
    resolution: str = "1280x720"
    fps: int = 30
    is_prerecorded: bool = False

class DatasetCaptureResponseSchema(BaseModel):
    status: str
    frame_id: str
    image_filename: str
    json_filename: str
    objects_count: int
    person_detected: bool
    timestamp: str

class GeminiVerificationRequestSchema(BaseModel):
    prompt: Optional[str] = None
    step_name: Optional[str] = None

class GeminiVerificationResponseSchema(BaseModel):
    status: str
    verified: bool
    explanation: str
    detected_action: Optional[str] = None
    confidence: Optional[float] = None
    timestamp: str
