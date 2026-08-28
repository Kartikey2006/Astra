import asyncio
import time
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.core.config import settings
from app.storage.database import init_db
from app.api.endpoints import (
    router as api_router,
    sequence_engine,
    har_model,
    camera_manager,
    temporal_buffer,
    perception_pipeline
)
from app.websocket.ws_manager import ws_manager
from app.schemas.schemas import SystemTelemetrySchema, HARPredictionSchema
from app.logging.structured_logger import logger

telemetry_task = None

async def telemetry_loop():
    """
    Background asyncio loop running real-time video capture, decoupled perception pipeline,
    temporal interaction activity prediction, Sequence Validation Engine state update,
    and WebSocket broadcast.
    Runs continuously offline at target 30 FPS.
    """
    print("[Main Engine] Telemetry broadcast loop started.")

    while True:
        try:
            start_time = time.time()

            # 1. Read camera frame (instant from background reader)
            success, frame, fps = camera_manager.get_frame()
            if success and frame is not None:
                temporal_buffer.add_frame(frame)

            # 2. Process Perception Layer (Decoupled Objects, Pose, Hand Interactions)
            perception_res = perception_pipeline.process_frame(frame)

            # 3. HAR Activity Prediction via Temporal Interaction Engine constrained by FSM
            current_fsm_state = sequence_engine.get_state()
            if hasattr(har_model, "process_features"):
                pred_dict = har_model.process_features(
                    pose_keypoints=perception_res.pose_keypoints,
                    objects=perception_res.objects,
                    fsm_step_id=current_fsm_state.current_step_id,
                    expected_actions=current_fsm_state.expected_actions
                )
            else:
                pred_dict = har_model.predict_activity(frame)

            pred_schema = HARPredictionSchema(**pred_dict)

            # 4. Sequence Validation Engine State Update with Temporal Hysteresis
            seq_state = sequence_engine.update(
                detected_action=pred_schema.activity,
                confidence=pred_schema.confidence
            )

            # 5. Strict De-duplicated Event Logging (Only on confirmed step transition or alert)
            is_significant_event = (
                seq_state.alert_triggered or
                seq_state.status in ["CORRECT_ACTION", "OUT_OF_SEQUENCE", "STEP_SKIPPED", "COMPLETED"]
            )

            if is_significant_event:
                exp_id = sequence_engine.experiment.experiment_id if sequence_engine.experiment else "NOTEBOOK_EXP_01"
                logger.log_event_deduplicated(
                    experiment_id=exp_id,
                    step_id=seq_state.current_step_id,
                    step_name=seq_state.current_step_name,
                    expected_actions=seq_state.expected_actions,
                    detected_activity=pred_schema.activity,
                    confidence=pred_schema.confidence,
                    status=seq_state.status,
                    alert=seq_state.alert_message if seq_state.alert_triggered else None
                )

            # 6. Compute Loop Latency
            latency_ms = round((time.time() - start_time) * 1000.0, 2)

            # 7. Construct Honest System Telemetry
            exp_id = sequence_engine.experiment.experiment_id if sequence_engine.experiment else "NOTEBOOK_EXP_01"
            telemetry = SystemTelemetrySchema(
                experiment_id=exp_id,
                fps=fps,
                inference_fps=perception_res.inference_fps,
                latency_ms=latency_ms,
                sequence_state=seq_state,
                prediction=pred_schema,
                perception=perception_res,
                camera_active=camera_manager.is_active,
                mock_mode=pred_schema.is_mock,
                cloud_verification_active=bool(getattr(settings, "ENABLE_GEMINI", True))
            )

            # 8. Broadcast over WebSocket
            await ws_manager.broadcast(telemetry)

            # Maintain ~30 FPS loop rate
            elapsed = time.time() - start_time
            sleep_time = max(0.01, (1.0 / settings.STREAM_FPS) - elapsed)
            await asyncio.sleep(sleep_time)

        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"[Main Engine] Telemetry loop error: {e}")
            await asyncio.sleep(0.05)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global telemetry_task
    # Startup
    init_db()
    telemetry_task = asyncio.create_task(telemetry_loop())
    yield
    # Shutdown
    if telemetry_task:
        telemetry_task.cancel()
    if hasattr(har_model, "stop_async_inference"):
        har_model.stop_async_inference()
    perception_pipeline.stop()
    camera_manager.release()
    print("[Main Engine] Shutdown complete.")

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root_status():
    """Root health and system status endpoint."""
    return {
        "status": "ONLINE",
        "system": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "camera_active": camera_manager.is_active,
        "camera_source": camera_manager.source,
        "har_model_type": settings.HAR_MODEL_TYPE,
        "sequence_engine_status": sequence_engine.status,
        "offline_mode": True,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

from app.api.dataset_endpoints import router as dataset_router

app.include_router(api_router, prefix=settings.API_PREFIX)
app.include_router(dataset_router, prefix=settings.API_PREFIX)

@app.websocket("/ws/telemetry")
async def websocket_endpoint(websocket: WebSocket):
    await ws_manager.connect(websocket)
    try:
        while True:
            # Keep connection open and receive any client message
            msg = await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception as e:
        ws_manager.disconnect(websocket)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        reload_dirs=["app"] if settings.DEBUG else None,
        reload_excludes=["venv/*", ".venv/*", "**/site-packages/*", "data/*", "logs/*", "*.pyc"] if settings.DEBUG else None
    )
