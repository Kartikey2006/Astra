import random
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from app.har.base_har import HARModel

class MockHARModel(HARModel):
    """
    Mock Activity Detector for development, testing, and SIH demonstration.
    Simulates temporal activity predictions, confidence values, and score distributions.
    Allows manual triggers for SIH demo validation.
    """

    SUPPORTED_ACTIVITIES = [
        "STERILIZE_SURFACE",
        "WIPE_CONTAINMENT_AREA",
        "INSPECT_CONTAINER",
        "CHECK_VIAL_LABEL",
        "PIPETTE_LIQUID",
        "DISPENSE_REAGENT",
        "VORTEX_SAMPLE",
        "MIX_TUBE",
        "PLACE_IN_CENTRIFUGE",
        "LOAD_ROTOR",
        "CLOSE_LID",
        "LATCH_CHAMBER",
        "STORE_FREEZER",
        "TRANSFER_TO_MELFI",
        "IDLE_STANDBY",
        "UNEXPECTED_MOVEMENT"
    ]

    def __init__(self):
        self._override_action: Optional[str] = None
        self._override_confidence: Optional[float] = None
        self._current_target_action: str = "STERILIZE_SURFACE"
        self._noise_probability: float = 0.05  # 5% baseline noise

    def set_target_action(self, action: str):
        """Update expected active target action."""
        if action in self.SUPPORTED_ACTIVITIES or True:
            self._current_target_action = action

    def trigger_override(self, action: str, confidence: float = 0.95):
        """Force a specific prediction for SIH demo step simulation."""
        self._override_action = action
        self._override_confidence = confidence

    def clear_override(self):
        """Resume standard simulation."""
        self._override_action = None
        self._override_confidence = None

    def predict_activity(self, video_clip: Any = None) -> Dict[str, Any]:
        """Generate prediction result."""
        # 1. Check for SIH Demo Override
        if self._override_action:
            activity = self._override_action
            confidence = self._override_confidence if self._override_confidence else round(random.uniform(0.88, 0.98), 3)
        else:
            # 2. Simulate baseline model inference
            if random.random() < self._noise_probability:
                # Random noise / unexpected action
                activity = random.choice([a for a in self.SUPPORTED_ACTIVITIES if a != self._current_target_action])
                confidence = round(random.uniform(0.40, 0.65), 3)
            else:
                activity = self._current_target_action
                confidence = round(random.uniform(0.82, 0.97), 3)

        # Build raw confidence score distribution
        raw_scores = {}
        remaining_prob = max(0.0, 1.0 - confidence)
        other_activities = [a for a in self.SUPPORTED_ACTIVITIES if a != activity]
        
        raw_scores[activity] = confidence
        num_others = len(other_activities)
        if num_others > 0:
            random_splits = [random.random() for _ in range(num_others)]
            total_split = sum(random_splits)
            for act, spl in zip(other_activities, random_splits):
                raw_scores[act] = round((spl / total_split) * remaining_prob, 4)

        return {
            "activity": activity,
            "confidence": confidence,
            "raw_scores": raw_scores,
            "is_mock": True,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

    def get_supported_activities(self) -> List[str]:
        return self.SUPPORTED_ACTIVITIES
