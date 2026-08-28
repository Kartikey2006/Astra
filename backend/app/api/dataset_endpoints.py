from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

from app.dataset.har_dataset_manager import har_dataset_manager
from app.dataset.yolo_dataset_manager import yolo_dataset_manager

router = APIRouter(prefix="/dataset", tags=["dataset"])

class ClipRequestSchema(BaseModel):
    source_video: str
    start_seconds: float
    end_seconds: float
    label: str
    subject_id: Optional[str] = "Subject_01"
    session_id: Optional[str] = "Session_01"

class UpdateClassesSchema(BaseModel):
    har_activity_classes: Optional[List[str]] = None
    experiment_object_classes: Optional[List[str]] = None

class SplitRequestSchema(BaseModel):
    train_ratio: float = Field(0.70, ge=0.1, le=0.9)
    val_ratio: float = Field(0.15, ge=0.0, le=0.5)
    test_ratio: float = Field(0.15, ge=0.0, le=0.5)

class ExtractFramesRequestSchema(BaseModel):
    video_filename: str
    sampling_interval_sec: float = 1.0
    output_prefix: Optional[str] = None

@router.get("/classes")
def get_dataset_classes():
    return har_dataset_manager.get_classes()

@router.post("/classes")
def update_dataset_classes(body: UpdateClassesSchema):
    updated = har_dataset_manager.update_classes(
        har_classes=body.har_activity_classes,
        object_classes=body.experiment_object_classes
    )
    # Also update YOLO data.yaml
    yolo_dataset_manager.generate_yolo_yaml(classes=updated.get("experiment_object_classes", []))
    return {"status": "SUCCESS", "classes": updated}

@router.get("/videos")
def list_raw_videos():
    return har_dataset_manager.list_raw_videos()

@router.post("/clip")
def extract_video_clip(body: ClipRequestSchema):
    try:
        entry = har_dataset_manager.extract_clip(
            source_video=body.source_video,
            start_sec=body.start_seconds,
            end_sec=body.end_seconds,
            label=body.label,
            subject_id=body.subject_id or "Subject_01",
            session_id=body.session_id or "Session_01"
        )
        return {"status": "SUCCESS", "clip": entry}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/annotations")
def get_annotations():
    return har_dataset_manager.get_all_metadata()

@router.post("/split")
def generate_dataset_splits(body: SplitRequestSchema):
    res = har_dataset_manager.generate_splits(
        train_ratio=body.train_ratio,
        val_ratio=body.val_ratio,
        test_ratio=body.test_ratio
    )
    return res

@router.get("/stats")
def get_dataset_statistics():
    har_stats = har_dataset_manager.get_dataset_statistics()
    yolo_stats = yolo_dataset_manager.get_dataset_stats()
    return {
        "har_dataset": har_stats,
        "yolo_dataset": yolo_stats
    }

@router.post("/extract-frames")
def extract_frames_for_yolo(body: ExtractFramesRequestSchema):
    try:
        frames = yolo_dataset_manager.extract_frames_from_video(
            video_filename=body.video_filename,
            sampling_interval_sec=body.sampling_interval_sec,
            output_prefix=body.output_prefix
        )
        return {"status": "SUCCESS", "extracted_frames_count": len(frames), "frames": frames}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
