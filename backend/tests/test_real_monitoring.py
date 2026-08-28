import pytest
import time
import numpy as np
from app.vision.perception_pipeline import CentroidIoUTracker, PoseEstimator, ObjectDetector, PerceptionPipeline
from app.vision.gemini_detector import GeminiDetector
from app.har.temporal_interaction_engine import TemporalInteractionEngine
from app.experiment.sequence_engine import SequenceValidationEngine
from app.logging.structured_logger import StructuredLogger
from app.voice.voice_service import VoiceAlertService
from app.schemas.schemas import BoundingBoxSchema, PoseKeypointSchema

def test_tracker_no_fabrication():
    """Verify tracker never generates fake objects from empty detections."""
    tracker = CentroidIoUTracker(max_disappeared_frames=5)
    tracked = tracker.update([], timestamp=time.time())
    assert len(tracked) == 0

def test_gemini_json_parsing():
    """Verify GeminiDetector parses structured JSON with normalized coordinates."""
    detector = GeminiDetector.__new__(GeminiDetector)
    raw_json = """
    {
      "objects": [
        {
          "label": "notebook",
          "confidence": 0.96,
          "box_2d": [150, 200, 750, 600]
        },
        {
          "label": "pen",
          "confidence": 0.92,
          "box_2d": [300, 650, 800, 700]
        }
      ]
    }
    """
    parsed = detector._parse_gemini_json(raw_json)
    assert len(parsed) == 2
    assert parsed[0]["label"] == "NOTEBOOK"
    assert parsed[0]["confidence"] == 0.96
    # Coordinates normalized 0..1: [xmin, ymin, xmax, ymax]
    assert parsed[0]["bbox"] == [0.200, 0.150, 0.600, 0.750]
    assert parsed[0]["source"] == "GEMINI"

    assert parsed[1]["label"] == "PEN"
    assert parsed[1]["confidence"] == 0.92
    assert parsed[1]["bbox"] == [0.650, 0.300, 0.700, 0.800]

def test_priority_merging_gemini_over_yolo():
    """Verify Gemini's semantic NOTEBOOK label overrides YOLO's PHONE label for overlapping regions."""
    pipeline = PerceptionPipeline.__new__(PerceptionPipeline)
    gemini_dets = [
        {"label": "NOTEBOOK", "confidence": 0.95, "bbox": [0.2, 0.2, 0.6, 0.7], "source": "GEMINI"}
    ]
    # YOLO misclassified the same region as PHONE
    yolo_dets = [
        {"label": "PHONE", "confidence": 0.60, "bbox": [0.22, 0.21, 0.58, 0.69], "source": "YOLO"},
        {"label": "PERSON", "confidence": 0.88, "bbox": [0.05, 0.05, 0.50, 0.90], "source": "YOLO"}
    ]

    merged = pipeline._merge_priority_detections(gemini_dets, yolo_dets)
    labels = [d["label"] for d in merged]
    assert "NOTEBOOK" in labels
    assert "PERSON" in labels
    # Conflicting PHONE detection is superseded by NOTEBOOK
    assert "PHONE" not in labels

def test_tracker_single_person_deduplication():
    """Verify tracker keeps only 1 person track even if detector outputs multiple person boxes."""
    tracker = CentroidIoUTracker(max_disappeared_frames=5)
    t0 = time.time()
    dets = [
        {"label": "PERSON", "confidence": 0.88, "bbox": [0.1, 0.1, 0.5, 0.9]},
        {"label": "PERSON", "confidence": 0.55, "bbox": [0.12, 0.12, 0.52, 0.92]},
        {"label": "NOTEBOOK", "confidence": 0.85, "bbox": [0.3, 0.4, 0.7, 0.8]}
    ]
    tracked = tracker.update(dets, timestamp=t0)
    person_tracks = [t for t in tracked if t.label == "PERSON"]
    assert len(person_tracks) == 1
    assert person_tracks[0].confidence >= 0.80

def test_no_put_down_pen_during_pick_up_pen_step():
    """Verify engine never emits PUT_DOWN_PEN when Step 2 (PICK_UP_PEN) is expected."""
    engine = TemporalInteractionEngine(history_len=20)
    engine.set_fsm_context(step_id=2, expected_actions=["PICK_UP_PEN"])

    notebook_obj = BoundingBoxSchema(label="NOTEBOOK", confidence=0.88, box=[0.2, 0.3, 0.6, 0.8], is_stationary=True)
    pen_obj = BoundingBoxSchema(label="PEN", confidence=0.85, box=[0.7, 0.5, 0.8, 0.6], is_stationary=True, velocity=[0.0, 0.0])
    wrist_kp = PoseKeypointSchema(joint="RIGHT_WRIST", x=0.50, y=0.50, visibility=0.90)

    for _ in range(5):
        pred = engine.process_features(
            pose_keypoints=[wrist_kp],
            objects=[notebook_obj, pen_obj],
            fsm_step_id=2,
            expected_actions=["PICK_UP_PEN"]
        )

    assert pred["activity"] != "PUT_DOWN_PEN"
    assert pred["activity"] in ["IDLE_STANDBY", "PICK_UP_PEN"]

def test_sequence_engine_fsm_transitions():
    """Verify FSM state machine transitions through the 5 steps with temporal confirmation."""
    engine = SequenceValidationEngine(confidence_threshold=0.40, confirmation_frames=3)
    engine.start_experiment()
    assert engine.status == "IN_PROGRESS"
    assert engine.current_step_index == 0  # Step 1: OPEN_NOTEBOOK

    # Frame 1
    state1 = engine.update("OPEN_NOTEBOOK", 0.85)
    assert state1.status == "IN_PROGRESS"
    assert state1.consecutive_matches == 1

    # Frame 2
    state2 = engine.update("OPEN_NOTEBOOK", 0.88)
    assert state2.status == "IN_PROGRESS"
    assert state2.consecutive_matches == 2

    # Frame 3 -> advances to Step 2
    state3 = engine.update("OPEN_NOTEBOOK", 0.90)
    assert state3.current_step_id == 2  # Advanced to Step 2: PICK_UP_PEN
    assert state3.consecutive_matches == 0
