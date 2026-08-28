import os
import json
import cv2
import time
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Body
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.core.config import settings
from app.storage.database import get_db, DBEventLog
from app.schemas.schemas import (
    ExperimentSchema,
    SequenceValidationStateSchema,
    CameraConfigSchema,
    EventLogEntrySchema,
    DatasetCaptureResponseSchema,
    GeminiVerificationRequestSchema,
    GeminiVerificationResponseSchema
)
from app.experiment.sequence_engine import SequenceValidationEngine
from app.har.mock_har import MockHARModel
from app.har.local_har import LocalHARModel
from app.har.temporal_interaction_engine import TemporalInteractionEngine
from app.streaming.camera_manager import CameraManager
from app.streaming.temporal_buffer import RollingTemporalBuffer
from app.logging.structured_logger import logger
from app.vision.perception_pipeline import PerceptionPipeline

router = APIRouter()

# Global Instances
temporal_buffer = RollingTemporalBuffer(max_duration_sec=3.0)
perception_pipeline = PerceptionPipeline()
sequence_engine = SequenceValidationEngine(
    confidence_threshold=settings.CONFIDENCE_THRESHOLD,
    confirmation_frames=settings.CONFIRMATION_FRAMES
)

# Initialize Temporal Interaction Engine
if settings.HAR_MODEL_TYPE == "temporal_interaction":
    har_model = TemporalInteractionEngine()
elif settings.HAR_MODEL_TYPE == "local":
    har_model = LocalHARModel(model_path=settings.HAR_MODEL_PATH)
else:
    har_model = MockHARModel()

camera_manager = CameraManager(source=settings.DEFAULT_CAMERA_SOURCE)

# Load default experiment on launch
def _load_default_exp():
    default_path = os.path.join(settings.EXPERIMENTS_DIR, "notebook_experiment.json")
    if os.path.exists(default_path):
        try:
            with open(default_path, "r") as f:
                data = json.load(f)
                sequence_engine.load_experiment(data)
                print(f"[API] Default notebook experiment loaded.")
        except Exception as e:
            print(f"[API] Error loading notebook experiment: {e}")

_load_default_exp()

@router.get("/health", response_model=Dict[str, Any])
def health_check():
    return {
        "status": "ONLINE",
        "system": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "har_model_type": settings.HAR_MODEL_TYPE,
        "camera_active": camera_manager.is_active,
        "sequence_engine_status": sequence_engine.status,
        "offline_mode": True,
        "cloud_verification_available": bool(settings.GEMINI_API_KEY)
    }

@router.get("/experiments/list", response_model=List[Dict[str, Any]])
def list_experiments():
    exp_files = []
    if os.path.exists(settings.EXPERIMENTS_DIR):
        for fname in os.listdir(settings.EXPERIMENTS_DIR):
            if fname.endswith(".json"):
                fpath = os.path.join(settings.EXPERIMENTS_DIR, fname)
                try:
                    with open(fpath, "r") as f:
                        data = json.load(f)
                        exp_files.append({
                            "id": data.get("experiment_id", fname),
                            "name": data.get("name", fname),
                            "description": data.get("description", ""),
                            "filename": fname,
                            "total_steps": len(data.get("steps", []))
                        })
                except Exception:
                    pass
    return exp_files

@router.post("/experiments/load/{filename}")
def load_experiment(filename: str):
    fpath = os.path.join(settings.EXPERIMENTS_DIR, filename)
    if not os.path.exists(fpath):
        raise HTTPException(status_code=404, detail=f"Experiment file '{filename}' not found.")
    try:
        with open(fpath, "r") as f:
            data = json.load(f)
            sequence_engine.load_experiment(data)
            return {"status": "SUCCESS", "message": f"Loaded experiment '{data.get('name')}'", "experiment": data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/experiments/start")
def start_experiment():
    sequence_engine.start_experiment()
    return {"status": "SUCCESS", "message": "Experiment active tracking started."}

@router.post("/experiments/reset")
def reset_experiment():
    sequence_engine.reset()
    if isinstance(har_model, MockHARModel):
        har_model.clear_override()
    return {"status": "SUCCESS", "message": "Experiment state reset to Step 1."}

@router.post("/experiments/skip-step")
def skip_step():
    sequence_engine.skip_current_step()
    return {"status": "SUCCESS", "message": "Step skipped successfully."}

@router.get("/experiments/state", response_model=SequenceValidationStateSchema)
def get_experiment_state():
    return sequence_engine.get_state()

@router.get("/camera/status", response_model=Dict[str, Any])
def get_camera_status():
    return {
        "source": camera_manager.source,
        "is_active": camera_manager.is_active,
        "fps": camera_manager.computed_fps,
        "is_prerecorded": camera_manager.is_prerecorded
    }

def _mjpeg_frame_generator():
    while True:
        jpeg_bytes = camera_manager.get_latest_jpeg()
        if jpeg_bytes is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg_bytes + b'\r\n')
            time.sleep(0.033)
        else:
            success, frame, _ = camera_manager.get_frame()
            if success and frame is not None:
                jpeg_bytes = camera_manager.get_latest_jpeg()
                if jpeg_bytes is not None:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + jpeg_bytes + b'\r\n')
            time.sleep(0.05)

@router.get("/camera/stream")
def get_video_stream():
    """Live MJPEG video stream endpoint for camera feed."""
    return StreamingResponse(
        _mjpeg_frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@router.post("/camera/source")
def set_camera_source(config: CameraConfigSchema):
    camera_manager.initialize_source(config.source)
    return {"status": "SUCCESS", "source": config.source, "is_active": camera_manager.is_active}

@router.get("/logs", response_model=List[EventLogEntrySchema])
def get_logs(limit: int = Query(50, ge=1, le=500)):
    return logger.get_recent_logs(limit=limit)

@router.get("/reports/summary")
def generate_report():
    state = sequence_engine.get_state()
    exp = sequence_engine.experiment
    recent_logs = logger.get_recent_logs(limit=100)
    violations_count = sum(1 for log in recent_logs if log.status in ["OUT_OF_SEQUENCE", "STEP_SKIPPED"])
    
    return {
        "report_id": f"REP_{int(time.time())}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "experiment_id": exp.experiment_id if exp else "N/A",
        "experiment_name": exp.name if exp else "N/A",
        "final_status": state.status,
        "completed_steps": state.current_step_id if state.status == "COMPLETED" else max(0, state.current_step_id - 1),
        "total_steps": state.total_steps,
        "completion_percentage": state.completion_percentage,
        "procedural_violations_count": violations_count,
        "logs": recent_logs
    }

@router.get("/model/status")
def get_model_status():
    return {
        "model_type": settings.HAR_MODEL_TYPE,
        "is_mock": isinstance(har_model, MockHARModel),
        "supported_activities": har_model.get_supported_activities() if hasattr(har_model, "get_supported_activities") else [],
        "confidence_threshold": settings.CONFIDENCE_THRESHOLD,
        "confirmation_frames": settings.CONFIRMATION_FRAMES,
        "model_name": "TEMPORAL INTERACTION ENGINE",
        "training_data": "DETERMINISTIC GEOMETRY + TRACKING"
    }

@router.post("/dataset/capture", response_model=DatasetCaptureResponseSchema)
def capture_dataset_sample():
    """
    Saves current camera frame, actual object detections, timestamps,
    pose keypoints, and track IDs to data/bootstrap/ for future model training.
    """
    success, frame, _ = camera_manager.get_frame()
    if not success or frame is None:
        raise HTTPException(status_code=503, detail="Camera frame unavailable for capture.")

    timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    frame_id = f"frame_{timestamp_str}"
    
    # Get perception data
    perception = perception_pipeline.process_frame(frame)
    
    # Save Image
    img_filename = f"{frame_id}.jpg"
    img_path = os.path.join(settings.BOOTSTRAP_DIR, img_filename)
    cv2.imwrite(img_path, frame)

    # Save Annotations JSON
    json_filename = f"{frame_id}.json"
    json_path = os.path.join(settings.BOOTSTRAP_DIR, json_filename)
    annotation_data = {
        "frame_id": frame_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "image_filename": img_filename,
        "person_detected": perception.person_detected,
        "person_confidence": perception.person_confidence,
        "person_box": perception.person_box,
        "objects": [obj.dict() for obj in perception.objects],
        "pose_keypoints": [kp.dict() for kp in perception.pose_keypoints],
        "interactions": [inter.dict() for inter in perception.interactions],
        "fsm_step": sequence_engine.current_step_index + 1,
        "expected_action": sequence_engine.steps[sequence_engine.current_step_index].expected_actions if sequence_engine.steps else []
    }

    with open(json_path, "w") as f:
        json.dump(annotation_data, f, indent=2)

    return DatasetCaptureResponseSchema(
        status="SUCCESS",
        frame_id=frame_id,
        image_filename=img_filename,
        json_filename=json_filename,
        objects_count=len(perception.objects),
        person_detected=perception.person_detected,
        timestamp=datetime.now(timezone.utc).isoformat()
    )

@router.post("/verification/gemini", response_model=GeminiVerificationResponseSchema)
def verify_with_gemini(request: GeminiVerificationRequestSchema = Body(default_factory=GeminiVerificationRequestSchema)):
    """
    Optional secondary verifier using Google Gemini API.
    API key is read strictly from GEMINI_API_KEY environment variable.
    """
    api_key = settings.GEMINI_API_KEY or os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return GeminiVerificationResponseSchema(
            status="UNCONFIGURED",
            verified=False,
            explanation="GEMINI_API_KEY environment variable not set on backend. Cloud verification unavailable.",
            detected_action=None,
            confidence=None,
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    try:
        import urllib.request
        import base64

        success, frame, _ = camera_manager.get_frame()
        if not success or frame is None:
            return GeminiVerificationResponseSchema(
                status="FRAME_UNAVAILABLE",
                verified=False,
                explanation="No camera frame available for cloud verification.",
                timestamp=datetime.now(timezone.utc).isoformat()
            )

        # Encode JPEG
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        b64_image = base64.b64encode(buffer).decode('utf-8')

        seq_state = sequence_engine.get_state()
        step_name = request.step_name or seq_state.current_step_name
        expected = seq_state.expected_actions

        prompt = (
            f"You are an expert astronaut experiment verification system. "
            f"Current experiment step is: '{step_name}'. Expected actions: {expected}. "
            f"Analyze the image and tell whether the user is performing the expected action: "
            f"OPEN_NOTEBOOK, PICK_UP_PEN, WRITE_IN_NOTEBOOK, PUT_DOWN_PEN, or CLOSE_NOTEBOOK. "
            f"Respond concisely in JSON format: {{\"verified\": true/false, \"detected_action\": \"ACTION_NAME\", \"confidence\": 0.0-1.0, \"explanation\": \"short sentence\"}}"
        )

        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64_image}}
                ]
            }]
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'}
        )

        with urllib.request.urlopen(req, timeout=10) as response:
            res_data = json.loads(response.read().decode('utf-8'))
            text_resp = res_data["candidates"][0]["content"]["parts"][0]["text"]
            
            # Parse json from response
            cleaned_text = text_resp.strip().strip("`").replace("json", "").strip()
            parsed = json.loads(cleaned_text)

            return GeminiVerificationResponseSchema(
                status="SUCCESS",
                verified=bool(parsed.get("verified", False)),
                explanation=parsed.get("explanation", "Verification completed."),
                detected_action=parsed.get("detected_action"),
                confidence=float(parsed.get("confidence", 0.90)),
                timestamp=datetime.now(timezone.utc).isoformat()
            )

    except Exception as e:
        return GeminiVerificationResponseSchema(
            status="ERROR",
            verified=False,
            explanation=f"Gemini verification error: {str(e)}",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

@router.post("/demo/override")
def demo_override(action: str = Query(...), confidence: float = Query(0.95)):
    """Simulation trigger for test suite or demo presentations."""
    if isinstance(har_model, MockHARModel):
        har_model.trigger_override(action=action, confidence=confidence)
        return {"status": "SUCCESS", "overridden_action": action, "confidence": confidence}
    elif isinstance(har_model, TemporalInteractionEngine):
        har_model.set_target_action(action)
        return {"status": "SUCCESS", "target_action_set": action}
    return {"status": "ERROR", "message": "Override not supported."}

@router.post("/demo/clear-override")
def demo_clear_override():
    if isinstance(har_model, MockHARModel):
        har_model.clear_override()
    elif isinstance(har_model, TemporalInteractionEngine):
        har_model.set_target_action(None)
    return {"status": "SUCCESS", "message": "Override cleared."}
