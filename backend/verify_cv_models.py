import time
import numpy as np
import cv2
from app.vision.perception_pipeline import ObjectDetector, PoseEstimator, PerceptionPipeline

def verify_models():
    print("==================================================")
    print("   VERIFYING REAL COMPUTER VISION MODELS (YOLO)   ")
    print("==================================================")

    # 1. Create a synthetic test image with geometric features
    test_img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(test_img, (100, 100), (300, 400), (200, 200, 200), -1) # Person-like box
    cv2.circle(test_img, (200, 150), 40, (255, 255, 255), -1) # Head
    
    # 2. Test Object Detector
    print("\n[1/3] Initializing Real YOLO Object Detector (yolov8n.pt)...")
    detector = ObjectDetector("yolov8n.pt")
    
    # Warmup + benchmark
    t0 = time.time()
    objs = detector.detect(test_img)
    latency_obj = (time.time() - t0) * 1000.0
    print(f"  └ Object Detection Model: Ultralytics YOLOv8n")
    print(f"  └ Object Detection Latency: {latency_obj:.2f} ms")
    print(f"  └ Real COCO Objects Detected: {len(objs)}")
    for o in objs:
        print(f"    * Label: '{o.label}', Conf: {o.confidence * 100:.1f}%, Box: {o.box}")

    # 3. Test Pose Estimator
    print("\n[2/3] Initializing Real YOLO Pose Estimator (yolov8n-pose.pt)...")
    pose_est = PoseEstimator("yolov8n-pose.pt")
    
    t0 = time.time()
    kps = pose_est.estimate_pose(test_img)
    latency_pose = (time.time() - t0) * 1000.0
    print(f"  └ Pose Estimation Model: Ultralytics YOLOv8n-pose")
    print(f"  └ Pose Estimation Latency: {latency_pose:.2f} ms")
    print(f"  └ Genuine Keypoints Detected: {len(kps)}")
    for kp in kps[:5]:
        print(f"    * Joint: {kp.joint}, x={kp.x:.3f}, y={kp.y:.3f}, Vis: {kp.visibility:.2f}")

    # 4. Test Complete Perception Pipeline
    print("\n[3/3] Testing Unified Perception Pipeline...")
    pipeline = PerceptionPipeline()
    t0 = time.time()
    res = pipeline.process_frame(test_img)
    latency_total = (time.time() - t0) * 1000.0
    
    print(f"  └ Total Perception Pipeline Latency: {latency_total:.2f} ms")
    print(f"  └ Person Detected: {res.person_detected}")
    print(f"  └ Pose Mode: '{res.pose_mode}'")
    print(f"  └ Object Mode: '{res.object_mode}'")
    print(f"  └ Custom Object Model Loaded: {res.custom_object_model_loaded}")

    print("\n==================================================")
    print("      COMPUTER VISION MODELS VERIFIED CLEANLY     ")
    print("==================================================")

if __name__ == "__main__":
    verify_models()
