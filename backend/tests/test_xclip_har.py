import pytest
import numpy as np
from PIL import Image
from app.har.xclip_har import XCLIPHARModel, DEFAULT_ACTION_PROMPTS
from app.streaming.temporal_buffer import RollingTemporalBuffer

def test_temporal_buffer_operations():
    buffer = RollingTemporalBuffer(max_duration_sec=3.0, max_frames=60)
    assert buffer.size() == 0

    # Add 10 dummy frames
    for i in range(10):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        buffer.add_frame(frame)
        
    assert buffer.size() == 10
    
    # Sample 8 frames
    sampled = buffer.get_sampled_frames(num_frames=8, target_size=(64, 64))
    assert len(sampled) == 8
    assert isinstance(sampled[0], Image.Image)
    assert sampled[0].size == (64, 64)

def test_xclip_model_initialization():
    model = XCLIPHARModel(
        model_name="microsoft/xclip-base-patch16-zero-shot",
        num_frames=8,
        smoothing_window=3
    )
    assert model._is_loaded == True
    assert model.device.type in ["cpu", "cuda"]
    
    activities = model.get_supported_activities()
    assert "OPEN_NOTEBOOK" in activities
    assert "WRITE_IN_NOTEBOOK" in activities
    
    pred = model.predict_activity()
    assert "activity" in pred
    assert "confidence" in pred
    assert pred["mode"] == "ZERO_SHOT_HAR"
    assert pred["model"] == "X-CLIP"
    assert pred["training_data"] == "NONE"

def test_xclip_direct_clip_inference():
    model = XCLIPHARModel(
        model_name="microsoft/xclip-base-patch16-zero-shot",
        num_frames=8,
        smoothing_window=2
    )
    
    # Create 8 dummy RGB PIL images
    frames = [Image.fromarray(np.uint8(np.random.rand(224, 224, 3) * 255)) for _ in range(8)]
    res = model.predict_activity(frames)
    
    assert res["activity"] in model.get_supported_activities()
    assert 0.0 <= res["confidence"] <= 1.0
    assert len(res["top_candidates"]) > 0
    assert res["latency_ms"] >= 0.0
