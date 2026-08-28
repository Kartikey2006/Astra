# ASTRA Architecture & Design Specification

## System Overview

```
CAMERA / VIDEO INPUT
        |
        v
VIDEO CAPTURE LAYER (CameraManager)
        |
        v
PERCEPTION LAYER (PerceptionPipeline)
        ├── Person Detection
        ├── Object Detection (YOLO Schema)
        ├── Pose Estimation (Skeleton Keypoints)
        └── Hand/Object Interaction
        |
        v
TEMPORAL VIDEO BUFFER
        |
        v
HAR MODEL LAYER (HARModel Interface -> MockHARModel / LocalHARModel)
        |
        v
ACTIVITY + CONFIDENCE
        |
        v
SEQUENCE VALIDATION ENGINE (Finite-State Machine + Temporal Confidence Filter)
        ├── Correct Action -> Step Advance
        └── Out-of-Sequence / Skipped -> Voice Alert & Recovery Guidance
        |
        v
SYSTEM TELEMETRY & LOGS
        ├── React Space Operations Dashboard (WebSocket Client)
        ├── Structured Local Log Files (JSON/CSV)
        └── SQLite Metadata Storage
```

## Architectural Design Principles

1. **Separation of Perception & Logic Rules**:
   The PyTorch HAR model answers *"What action is currently occurring?"*.
   The deterministic Sequence Validation Engine answers *"Is this action correct at this step in the experiment?"*.
   This keeps sequence violations deterministic and eliminates false positive AI training overhead.

2. **Temporal Confidence Filtering**:
   State transitions require a confidence threshold ($C \ge 0.70$) across $N=3$ consecutive frames. Single noisy frames are filtered out to guarantee FSM stability.

3. **Offline-First & Zero Cloud Dependencies**:
   Runs locally on standalone computers onboard spacecraft. Voice synthesis utilizes offline `pyttsx3` and browser Web Audio API. SQLite is used for persistent local metadata.
