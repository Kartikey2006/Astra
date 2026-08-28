import time
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from app.schemas.schemas import PerceptionResultSchema, PoseKeypointSchema, BoundingBoxSchema

class FeatureExtractor:
    """
    Extracts structured geometric & kinematic interaction features from perception data.
    Feature vector format (16 dimensions):
    [
        0: wrist_x,
        1: wrist_y,
        2: wrist_vx,
        3: wrist_vy,
        4: wrist_speed,
        5: pen_cx,
        6: pen_cy,
        7: pen_speed,
        8: pen_moving_flag,
        9: hand_pen_dist,
        10: hand_pen_contact,
        11: nb_cx,
        12: nb_cy,
        13: hand_nb_dist,
        14: hand_nb_contact,
        15: pen_nb_dist
    ]
    """
    def __init__(self):
        self.prev_wrist_pos: Optional[Tuple[float, float]] = None
        self.prev_pen_pos: Optional[Tuple[float, float]] = None
        self.prev_time: float = time.time()

    def extract_features(
        self,
        pose_keypoints: List[PoseKeypointSchema],
        objects: List[BoundingBoxSchema]
    ) -> np.ndarray:
        now = time.time()
        dt = max(0.01, now - self.prev_time)
        self.prev_time = now

        # 1. Wrist Coordinates (Prefer Right Wrist, fallback to Left Wrist, fallback to center bottom)
        right_wrist = next((kp for kp in pose_keypoints if kp.joint == "RIGHT_WRIST"), None)
        left_wrist = next((kp for kp in pose_keypoints if kp.joint == "LEFT_WRIST"), None)
        active_wrist = right_wrist or left_wrist

        if active_wrist:
            wx, wy = active_wrist.x, active_wrist.y
        else:
            wx, wy = 0.5, 0.8  # Default resting hand position

        # Hand Velocity
        if self.prev_wrist_pos:
            w_vx = (wx - self.prev_wrist_pos[0]) / dt
            w_vy = (wy - self.prev_wrist_pos[1]) / dt
            w_speed = float(np.sqrt(w_vx**2 + w_vy**2))
        else:
            w_vx, w_vy, w_speed = 0.0, 0.0, 0.0
        self.prev_wrist_pos = (wx, wy)

        # 2. Pen Tracking
        pen_obj = next((o for o in objects if "pen" in o.label.lower()), None)
        if pen_obj:
            pen_cx = (pen_obj.box[0] + pen_obj.box[2]) / 2.0
            pen_cy = (pen_obj.box[1] + pen_obj.box[3]) / 2.0
        else:
            pen_cx, pen_cy = 0.80, 0.65

        # Pen Velocity & Moving Flag
        if self.prev_pen_pos:
            p_vx = (pen_cx - self.prev_pen_pos[0]) / dt
            p_vy = (pen_cy - self.prev_pen_pos[1]) / dt
            p_speed = float(np.sqrt(p_vx**2 + p_vy**2))
        else:
            p_speed = 0.0
        self.prev_pen_pos = (pen_cx, pen_cy)
        pen_moving = 1.0 if p_speed > 0.08 else 0.0

        # 3. Notebook Tracking
        nb_obj = next((o for o in objects if "notebook" in o.label.lower() or "book" in o.label.lower()), None)
        if nb_obj:
            nb_cx = (nb_obj.box[0] + nb_obj.box[2]) / 2.0
            nb_cy = (nb_obj.box[1] + nb_obj.box[3]) / 2.0
        else:
            nb_cx, nb_cy = 0.50, 0.65

        # 4. Spatial Proximities & Contacts
        hand_pen_dist = float(np.sqrt((wx - pen_cx)**2 + (wy - pen_cy)**2))
        hand_pen_contact = 1.0 if hand_pen_dist < 0.12 else 0.0

        hand_nb_dist = float(np.sqrt((wx - nb_cx)**2 + (wy - nb_cy)**2))
        hand_nb_contact = 1.0 if hand_nb_dist < 0.20 else 0.0

        pen_nb_dist = float(np.sqrt((pen_cx - nb_cx)**2 + (pen_cy - nb_cy)**2))

        # Clamp & Normalize Features
        feature_vec = np.array([
            np.clip(wx, 0.0, 1.0),
            np.clip(wy, 0.0, 1.0),
            np.clip(w_vx, -5.0, 5.0),
            np.clip(w_vy, -5.0, 5.0),
            np.clip(w_speed, 0.0, 10.0),
            np.clip(pen_cx, 0.0, 1.0),
            np.clip(pen_cy, 0.0, 1.0),
            np.clip(p_speed, 0.0, 10.0),
            pen_moving,
            np.clip(hand_pen_dist, 0.0, 1.5),
            hand_pen_contact,
            np.clip(nb_cx, 0.0, 1.0),
            np.clip(nb_cy, 0.0, 1.0),
            np.clip(hand_nb_dist, 0.0, 1.5),
            hand_nb_contact,
            np.clip(pen_nb_dist, 0.0, 1.5)
        ], dtype=np.float32)

        return feature_vec
