import numpy as np
from typing import Tuple, List, Dict

ACTION_LABELS = [
    "IDLE_STANDBY",
    "OPEN_NOTEBOOK",
    "PICK_UP_PEN",
    "WRITE_IN_NOTEBOOK",
    "PUT_DOWN_PEN",
    "CLOSE_NOTEBOOK"
]

ACTION_TO_ID = {act: i for i, act in enumerate(ACTION_LABELS)}
ID_TO_ACTION = {i: act for i, act in enumerate(ACTION_LABELS)}

class SyntheticTrajectoryGenerator:
    """
    Generates realistic synthetic spatial-temporal feature trajectories (30 frames, 16 features)
    for the 5 notebook procedural actions + idle standby.
    """
    def __init__(self, seq_len: int = 30):
        self.seq_len = seq_len
        self.num_features = 16

    def generate_sample(self, action_name: str) -> np.ndarray:
        T = self.seq_len
        features = np.zeros((T, self.num_features), dtype=np.float32)
        t_norm = np.linspace(0, 1, T)

        # Baseline noise scale
        noise = lambda s=0.015: np.random.normal(0, s, T)

        # Notebook default center
        nb_cx = 0.50 + np.random.uniform(-0.03, 0.03)
        nb_cy = 0.65 + np.random.uniform(-0.03, 0.03)
        # Pen holder default position
        pen_holder_x = 0.80 + np.random.uniform(-0.03, 0.03)
        pen_holder_y = 0.65 + np.random.uniform(-0.03, 0.03)

        if action_name == "IDLE_STANDBY":
            wx = 0.50 + noise(0.01)
            wy = 0.85 + noise(0.01)
            px = pen_holder_x + noise(0.005)
            py = pen_holder_y + noise(0.005)
            p_moving = np.zeros(T)

        elif action_name == "OPEN_NOTEBOOK":
            # Hand moves from rest -> notebook left edge -> sweeps right -> rests
            wx = 0.50 + 0.20 * np.sin(np.pi * t_norm) + noise(0.02)
            wy = 0.85 - 0.25 * np.sin(np.pi * t_norm) + noise(0.02)
            px = pen_holder_x + noise(0.005)
            py = pen_holder_y + noise(0.005)
            p_moving = np.zeros(T)

        elif action_name == "PICK_UP_PEN":
            # Hand reaches to pen holder -> grabs -> lifts to center
            wx = np.where(t_norm < 0.5, 0.50 + 0.30 * (t_norm / 0.5), 0.80 - 0.25 * ((t_norm - 0.5) / 0.5)) + noise(0.02)
            wy = np.where(t_norm < 0.5, 0.85 - 0.20 * (t_norm / 0.5), 0.65) + noise(0.02)
            px = np.where(t_norm < 0.5, pen_holder_x, pen_holder_x - 0.25 * ((t_norm - 0.5) / 0.5)) + noise(0.01)
            py = np.where(t_norm < 0.5, pen_holder_y, 0.65) + noise(0.01)
            p_moving = np.where(t_norm >= 0.5, 1.0, 0.0)

        elif action_name == "WRITE_IN_NOTEBOOK":
            # Hand & pen over notebook with rhythmic oscillating strokes
            freq = np.random.uniform(3.0, 5.0)
            wx = nb_cx + 0.04 * np.sin(2 * np.pi * freq * t_norm) + noise(0.01)
            wy = nb_cy + 0.03 * np.cos(2 * np.pi * freq * t_norm) + noise(0.01)
            px = wx + 0.01 + noise(0.005)
            py = wy + 0.01 + noise(0.005)
            p_moving = np.ones(T)

        elif action_name == "PUT_DOWN_PEN":
            # Hand carries pen from notebook to holder -> releases -> retracts
            wx = np.where(t_norm < 0.5, nb_cx + (pen_holder_x - nb_cx) * (t_norm / 0.5), pen_holder_x - 0.20 * ((t_norm - 0.5) / 0.5)) + noise(0.02)
            wy = np.where(t_norm < 0.5, 0.65, 0.65 + 0.20 * ((t_norm - 0.5) / 0.5)) + noise(0.02)
            px = np.where(t_norm < 0.5, nb_cx + (pen_holder_x - nb_cx) * (t_norm / 0.5), pen_holder_x) + noise(0.01)
            py = np.where(t_norm < 0.5, 0.65, pen_holder_y) + noise(0.01)
            p_moving = np.where(t_norm < 0.5, 1.0, 0.0)

        elif action_name == "CLOSE_NOTEBOOK":
            # Hand reaches across notebook right -> sweeps left to close cover -> retracts
            wx = 0.70 - 0.35 * t_norm + noise(0.02)
            wy = 0.65 + 0.10 * np.sin(np.pi * t_norm) + noise(0.02)
            px = pen_holder_x + noise(0.005)
            py = pen_holder_y + noise(0.005)
            p_moving = np.zeros(T)

        else:
            wx = 0.50 + noise(0.02)
            wy = 0.85 + noise(0.02)
            px = pen_holder_x + noise(0.01)
            py = pen_holder_y + noise(0.01)
            p_moving = np.zeros(T)

        # Compute derived kinematic velocities
        dt = 1.0 / T
        w_vx = np.gradient(wx, dt)
        w_vy = np.gradient(wy, dt)
        w_speed = np.sqrt(w_vx**2 + w_vy**2)

        p_vx = np.gradient(px, dt)
        p_vy = np.gradient(py, dt)
        p_speed = np.sqrt(p_vx**2 + p_vy**2)

        # Compute distances and contacts
        hand_pen_dist = np.sqrt((wx - px)**2 + (wy - py)**2)
        hand_pen_contact = np.where(hand_pen_dist < 0.12, 1.0, 0.0)

        hand_nb_dist = np.sqrt((wx - nb_cx)**2 + (wy - nb_cy)**2)
        hand_nb_contact = np.where(hand_nb_dist < 0.20, 1.0, 0.0)

        pen_nb_dist = np.sqrt((px - nb_cx)**2 + (py - nb_cy)**2)

        # Pack into 16D matrix
        features[:, 0] = np.clip(wx, 0.0, 1.0)
        features[:, 1] = np.clip(wy, 0.0, 1.0)
        features[:, 2] = np.clip(w_vx, -5.0, 5.0)
        features[:, 3] = np.clip(w_vy, -5.0, 5.0)
        features[:, 4] = np.clip(w_speed, 0.0, 10.0)
        features[:, 5] = np.clip(px, 0.0, 1.0)
        features[:, 6] = np.clip(py, 0.0, 1.0)
        features[:, 7] = np.clip(p_speed, 0.0, 10.0)
        features[:, 8] = p_moving
        features[:, 9] = np.clip(hand_pen_dist, 0.0, 1.5)
        features[:, 10] = hand_pen_contact
        features[:, 11] = np.clip(nb_cx, 0.0, 1.0)
        features[:, 12] = np.clip(nb_cy, 0.0, 1.0)
        features[:, 13] = np.clip(hand_nb_dist, 0.0, 1.5)
        features[:, 14] = hand_nb_contact
        features[:, 15] = np.clip(pen_nb_dist, 0.0, 1.5)

        return features

    def generate_dataset(self, samples_per_class: int = 500) -> Tuple[np.ndarray, np.ndarray]:
        X_list = []
        y_list = []

        for action_name in ACTION_LABELS:
            label_id = ACTION_TO_ID[action_name]
            for _ in range(samples_per_class):
                feat = self.generate_sample(action_name)
                X_list.append(feat)
                y_list.append(label_id)

        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.int64)

        # Shuffle dataset
        indices = np.random.permutation(len(X))
        return X[indices], y[indices]
