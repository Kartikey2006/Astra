import pytest
import numpy as np
from app.har.feature_extractor import FeatureExtractor
from app.har.synthetic_generator import SyntheticTrajectoryGenerator, ACTION_LABELS
from app.har.temporal_classifier_har import TemporalClassifierHARModel
from app.schemas.schemas import PoseKeypointSchema, BoundingBoxSchema

def test_feature_extractor():
    extractor = FeatureExtractor()
    
    kps = [
        PoseKeypointSchema(joint="RIGHT_WRIST", x=0.55, y=0.60, visibility=0.90)
    ]
    objs = [
        BoundingBoxSchema(label="NOTEBOOK (WORKSPACE ROI)", confidence=0.9, box=[0.25, 0.40, 0.75, 0.90]),
        BoundingBoxSchema(label="PEN (WORKSPACE ROI)", confidence=0.8, box=[0.75, 0.50, 0.90, 0.85])
    ]
    
    vec = extractor.extract_features(kps, objs)
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (16,)
    assert 0.0 <= vec[0] <= 1.0  # wx

def test_synthetic_generator():
    generator = SyntheticTrajectoryGenerator(seq_len=30)
    for act in ACTION_LABELS:
        sample = generator.generate_sample(act)
        assert sample.shape == (30, 16)
        
    X, y = generator.generate_dataset(samples_per_class=10)
    assert X.shape == (60, 30, 16)
    assert y.shape == (60,)

def test_temporal_classifier_model():
    model = TemporalClassifierHARModel(
        checkpoint_path="./ai/checkpoints/temporal_har.pt",
        seq_len=30
    )
    assert model.model_loaded == True
    
    kps = [PoseKeypointSchema(joint="RIGHT_WRIST", x=0.50, y=0.65, visibility=0.9)]
    objs = [BoundingBoxSchema(label="NOTEBOOK (WORKSPACE ROI)", confidence=0.9, box=[0.3, 0.4, 0.7, 0.9])]
    
    # Run warm iterations
    for _ in range(5):
        res = model.process_features(kps, objs)
    
    assert res["activity"] in ACTION_LABELS
    assert 0.0 <= res["confidence"] <= 1.0
    assert res["mode"] == "EXPERIMENT_LOCAL"
    assert res["model"] == "ASTRA Temporal Classifier"
    assert res["training_data"] == "SYNTHETIC FEATURES"
    assert res["latency_ms"] < 100.0  # Real-time sub-100ms on CPU (typically 0.5-5.0ms)
