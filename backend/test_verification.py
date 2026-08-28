import asyncio
import time
from datetime import datetime, timezone
from app.schemas.schemas import HARPredictionSchema, SystemTelemetrySchema, SequenceValidationStateSchema, PerceptionResultSchema
from app.har.mock_har import MockHARModel
from app.har.local_har import LocalHARModel
from app.experiment.sequence_engine import SequenceValidationEngine
from app.streaming.camera_manager import CameraManager
from app.vision.perception_pipeline import PerceptionPipeline
from app.api.endpoints import health_check

def run_tests():
    print("==================================================")
    print("       ASTRA SYSTEM VERIFICATION TEST SUITE       ")
    print("==================================================")

    # 1. Test Root/Health Route Data Structure
    print("\n[1/5] Testing Health Route...")
    health = health_check()
    assert health["status"] == "ONLINE"
    assert "har_model_type" in health
    print(f"  └ Health OK: {health}")

    # 2. Test HAR Predictions & Timestamp Serialization
    print("\n[2/5] Testing HAR Prediction & ISO-8601 Timestamp Validation...")
    mock_har = MockHARModel()
    pred_mock = mock_har.predict_activity()
    print(f"  └ MockHAR raw prediction: {pred_mock}")

    # Pass float or ISO timestamp to HARPredictionSchema to ensure NO validation error occurs
    schema1 = HARPredictionSchema(**pred_mock)
    print(f"  └ HARPredictionSchema (mock) timestamp: '{schema1.timestamp}' (Type: {type(schema1.timestamp)})")
    assert isinstance(schema1.timestamp, str)

    # Test float conversion validator
    pred_float = {"activity": "PIPETTE_LIQUID", "confidence": 0.95, "timestamp": time.time()}
    schema2 = HARPredictionSchema(**pred_float)
    print(f"  └ HARPredictionSchema (float timestamp converted): '{schema2.timestamp}'")
    assert isinstance(schema2.timestamp, str)
    assert "T" in schema2.timestamp

    # 3. Test Local HAR Fallback
    print("\n[3/5] Testing Local HAR Model Fallback...")
    local_har = LocalHARModel()
    pred_local = local_har.predict_activity()
    schema_local = HARPredictionSchema(**pred_local)
    assert isinstance(schema_local.timestamp, str)
    print(f"  └ LocalHAR prediction timestamp OK: '{schema_local.timestamp}'")

    # 4. Test Camera Capture Layer
    print("\n[4/5] Testing Camera Manager Frame Capture...")
    cam = CameraManager("0")
    success, frame, fps = cam.get_frame()
    assert success is True
    assert frame is not None
    print(f"  └ Camera frame read successfully: Shape={frame.shape}, FPS={fps}")

    # 5. Test Full Telemetry Object Serialization
    print("\n[5/5] Testing Full System Telemetry Serialization...")
    seq_engine = SequenceValidationEngine()
    perception = PerceptionPipeline()

    p_res = perception.process_frame(frame)
    seq_state = seq_engine.get_state()

    telemetry = SystemTelemetrySchema(
        experiment_id="BAS_EXP_01",
        fps=fps,
        latency_ms=12.5,
        sequence_state=seq_state,
        prediction=schema1,
        perception=p_res,
        camera_active=cam.is_active,
        mock_mode=schema1.is_mock
    )
    json_output = telemetry.model_dump_json()
    assert len(json_output) > 100
    print(f"  └ SystemTelemetry serialized cleanly to JSON! (Bytes={len(json_output)})")

    cam.release()
    print("\n==================================================")
    print("   ALL 5 VERIFICATION TESTS PASSED SUCCESSFULLY!  ")
    print("==================================================")

if __name__ == "__main__":
    run_tests()
