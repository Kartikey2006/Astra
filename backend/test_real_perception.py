import time
import numpy as np
import cv2
from app.vision.perception_pipeline import PerceptionPipeline, ObjectDetector, PoseEstimator
from app.streaming.camera_manager import CameraManager

def test_perception():
    print("==================================================")
    print("     ASTRA REAL COMPUTER VISION PERCEPTION TEST   ")
    print("==================================================")

    # 1. Initialize Camera
    cam = CameraManager("0")
    print(f"\n[1/4] Camera 0 Initialized. Active status: {cam.is_active}")

    # Capture real frame
    time.sleep(0.5)
    success, frame, fps = cam.get_frame()
    if not success or frame is None:
        print("  └ Warning: Could not read frame from camera 0, creating synthetic test frame")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(frame, "TEST", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    else:
        print(f"  └ Successfully captured real camera frame. Resolution: {frame.shape[1]}x{frame.shape[0]}")

    # 2. Test Real Object Detection
    print("\n[2/4] Testing Real YOLO Object Detector (yolov8n.pt)...")
    detector = ObjectDetector("yolov8n.pt")
    t0 = time.time()
    objects = detector.detect(frame)
    obj_latency = (time.time() - t0) * 1000.0
    print(f"  └ Object Detection Latency: {obj_latency:.2f} ms")
    print(f"  └ Genuine Detected Objects Count: {len(objects)}")
    for obj in objects:
        print(f"    - Class: '{obj.label}', Confidence: {obj.confidence * 100:.1f}%, BBox: {obj.box}")

    # 3. Test Real Pose Estimation
    print("\n[3/4] Testing Real YOLO Pose Estimator (yolov8n-pose.pt)...")
    pose_est = PoseEstimator("yolov8n-pose.pt")
    t0 = time.time()
    keypoints = pose_est.estimate_pose(frame)
    pose_latency = (time.time() - t0) * 1000.0
    print(f"  └ Pose Estimation Latency: {pose_latency:.2f} ms")
    print(f"  └ Genuine Detected Keypoints Count: {len(keypoints)}")
    for kp in keypoints[:5]:  # print first 5 keypoints
        print(f"    - Joint: {kp.joint}, (x={kp.x:.3f}, y={kp.y:.3f}), Visibility: {kp.visibility:.2f}")

    # 4. Test Complete Perception Pipeline
    print("\n[4/4] Testing Full Perception Pipeline Integration...")
    pipeline = PerceptionPipeline()
    t0 = time.time()
    res = pipeline.process_frame(frame)
    pipeline_latency = (time.time() - t0) * 1000.0
    print(f"  └ Pipeline Total Latency: {pipeline_latency:.2f} ms")
    print(f"  └ Person Detected: {res.person_detected}")
    print(f"  └ Objects Detected: {len(res.objects)}")
    print(f"  └ Keypoints Detected: {len(res.pose_keypoints)}")
    print(f"  └ Pose Mode: '{res.pose_mode}'")
    print(f"  └ Object Mode: '{res.object_mode}'")
    print(f"  └ Custom Object Model Loaded: {res.custom_object_model_loaded}")

    cam.release()
    print("\n==================================================")
    print("        REAL PERCEPTION TEST COMPLETED!           ")
    print("==================================================")

if __name__ == "__main__":
    test_perception()
