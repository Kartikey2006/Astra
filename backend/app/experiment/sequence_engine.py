import json
import time
from typing import List, Dict, Any, Optional
from app.schemas.schemas import ExperimentSchema, ExperimentStepSchema, SequenceValidationStateSchema
from app.voice.voice_service import voice_service

DEFAULT_NOTEBOOK_EXPERIMENT = {
    "experiment_id": "NOTEBOOK_EXP_01",
    "name": "Notebook Human Activity Recognition Experiment",
    "description": "5-step practical experiment protocol monitoring physical interactions with notebook and pen.",
    "version": "2.0.0",
    "author": "ASTRA Mission Operations",
    "steps": [
        {
            "id": 1,
            "name": "Open Notebook",
            "description": "Open the experiment notebook on the workstation.",
            "expected_actions": ["OPEN_NOTEBOOK"],
            "duration_seconds": 15,
            "required_objects": ["NOTEBOOK"]
        },
        {
            "id": 2,
            "name": "Pick Up Pen",
            "description": "Pick up the data recording pen from the desk surface.",
            "expected_actions": ["PICK_UP_PEN"],
            "duration_seconds": 10,
            "required_objects": ["PEN"]
        },
        {
            "id": 3,
            "name": "Write In Notebook",
            "description": "Write manual payload observations in the open notebook.",
            "expected_actions": ["WRITE_IN_NOTEBOOK"],
            "duration_seconds": 20,
            "required_objects": ["PEN", "NOTEBOOK"]
        },
        {
            "id": 4,
            "name": "Put Down Pen",
            "description": "Place the writing pen securely back on the workstation desk.",
            "expected_actions": ["PUT_DOWN_PEN"],
            "duration_seconds": 10,
            "required_objects": ["PEN"]
        },
        {
            "id": 5,
            "name": "Close Notebook",
            "description": "Close the experiment notebook to complete the protocol.",
            "expected_actions": ["CLOSE_NOTEBOOK"],
            "duration_seconds": 15,
            "required_objects": ["NOTEBOOK"]
        }
    ]
}

class SequenceValidationEngine:
    """
    Deterministic Finite-State Machine (FSM) for Experiment Sequence Validation.
    Applies temporal confirmation hysteresis, detects procedural deviations and skips,
    and coordinates voice prompts and step transitions.
    """
    def __init__(self, confidence_threshold: float = 0.40, confirmation_frames: int = 4):
        self.confidence_threshold = confidence_threshold
        self.confirmation_frames = confirmation_frames

        self.experiment: Optional[ExperimentSchema] = None
        self.steps: List[ExperimentStepSchema] = []
        self.current_step_index: int = 0
        
        self.status: str = "INITIALIZED"  # INITIALIZED, IN_PROGRESS, CORRECT_ACTION, OUT_OF_SEQUENCE, STEP_SKIPPED, COMPLETED, PAUSED
        self.consecutive_matches: int = 0
        self.last_matched_action: Optional[str] = None
        self.alert_triggered: bool = False
        self.alert_message: str = ""
        self.guidance: str = "Open the notebook to begin."
        self.last_confirmed_event: Optional[str] = None

        # Load default experiment
        self.load_experiment(DEFAULT_NOTEBOOK_EXPERIMENT)

    def load_experiment(self, experiment_data: Dict[str, Any]):
        """Loads experiment specification schema."""
        if isinstance(experiment_data, dict):
            self.experiment = ExperimentSchema(**experiment_data)
        else:
            self.experiment = experiment_data

        self.steps = self.experiment.steps
        self.current_step_index = 0
        self.status = "INITIALIZED"
        self.consecutive_matches = 0
        self.alert_triggered = False
        self.alert_message = ""
        self.last_confirmed_event = None
        
        if self.steps:
            first_step = self.steps[0]
            self.guidance = f"Ready for Step 1: {first_step.name}. Required: {', '.join(first_step.expected_actions)}"
        else:
            self.guidance = "Experiment contains no steps."

    def start_experiment(self):
        """Starts active experiment tracking."""
        if not self.steps:
            return
        self.current_step_index = 0
        self.status = "IN_PROGRESS"
        self.consecutive_matches = 0
        self.alert_triggered = False
        self.alert_message = ""
        first_step = self.steps[0]
        self.guidance = f"Proceed with Step 1: {first_step.name}."
        voice_service.speak(f"Experiment started. {first_step.name}.")

    def update(self, detected_action: str, confidence: float) -> SequenceValidationStateSchema:
        """
        Processes detected action with temporal hysteresis.
        Advances state only after sustained temporal confirmation.
        """
        if not self.experiment or not self.steps:
            return self.get_state(detected_action, confidence)

        if self.status == "COMPLETED":
            return self.get_state(detected_action, confidence)

        if self.status == "INITIALIZED":
            self.status = "IN_PROGRESS"

        current_step = self.steps[self.current_step_index]
        expected_actions = current_step.expected_actions

        # 1. Filter low confidence or idle background
        if confidence < self.confidence_threshold or detected_action == "IDLE_STANDBY":
            if self.consecutive_matches > 0:
                self.consecutive_matches -= 1
            return self.get_state(detected_action, confidence)

        # 2. Check if detected action matches current expected action
        is_expected = detected_action in expected_actions

        if is_expected:
            self.consecutive_matches += 1
            self.alert_triggered = False
            self.alert_message = ""

            # Check temporal confirmation threshold
            if self.consecutive_matches >= self.confirmation_frames:
                self.status = "CORRECT_ACTION"
                self.guidance = f"Step {current_step.id} ('{current_step.name}') verified!"
                self.last_confirmed_event = f"STEP_{current_step.id}_VERIFIED"
                
                # Auto-advance to next step
                self._advance_step()
            else:
                self.status = "IN_PROGRESS"
                self.guidance = f"Verifying {detected_action} ({self.consecutive_matches}/{self.confirmation_frames})..."

        else:
            # Action mismatch
            self.consecutive_matches = max(0, self.consecutive_matches - 1)

            # Check if this belongs to a future step (skip) or previous step
            matching_step_idx = self._find_matching_step_index(detected_action)

            if matching_step_idx is not None:
                if matching_step_idx > self.current_step_index:
                    # Skipped ahead
                    self.status = "STEP_SKIPPED"
                    skipped_step = self.steps[matching_step_idx]
                    self.alert_triggered = True
                    self.alert_message = f"Procedural violation! Skipped to Step {skipped_step.id} ({skipped_step.name}). Expected: Step {current_step.id} ({current_step.name})."
                    self.guidance = f"Step skipped. Return to Step {current_step.id}: {current_step.name}."
                    voice_service.speak(f"Step skipped. Return to {current_step.name}.")
                else:
                    # Out of order repeat
                    self.status = "OUT_OF_SEQUENCE"
                    self.alert_triggered = True
                    self.alert_message = f"Action '{detected_action}' out of sequence. Current expected step: Step {current_step.id} ({current_step.name})."
                    self.guidance = f"Please complete Step {current_step.id}: {current_step.name}."
                    voice_service.speak(f"Warning. Please complete {current_step.name} first.")
            else:
                # Ambiguous / unlisted action
                if detected_action not in ["IDLE_STANDBY", "NONE"]:
                    self.status = "OUT_OF_SEQUENCE"
                    self.alert_triggered = True
                    self.alert_message = f"Unexpected interaction '{detected_action}' during Step {current_step.id}."
                    self.guidance = f"Focus on Step {current_step.id}: {current_step.name}."
                    voice_service.speak(f"Warning. Perform {current_step.name}.")

        return self.get_state(detected_action, confidence)

    def _advance_step(self):
        """Advances finite state machine to next step."""
        completed_step = self.steps[self.current_step_index]
        if self.current_step_index + 1 < len(self.steps):
            self.current_step_index += 1
            self.consecutive_matches = 0
            next_step = self.steps[self.current_step_index]
            self.status = "IN_PROGRESS"
            self.guidance = f"Step verified. Proceed to Step {next_step.id}: {next_step.name}."
            voice_service.speak(f"Step verified. {next_step.name}.")
        else:
            # Experiment completed!
            self.status = "COMPLETED"
            self.guidance = "Experiment sequence complete! All steps verified."
            voice_service.speak("Experiment sequence complete.")

    def _find_matching_step_index(self, action: str) -> Optional[int]:
        """Finds step index where action is expected."""
        for idx, step in enumerate(self.steps):
            if action in step.expected_actions:
                return idx
        return None

    def skip_current_step(self):
        """Manually skip the current step."""
        if not self.steps or self.status == "COMPLETED":
            return
        skipped = self.steps[self.current_step_index]
        self._advance_step()
        self.alert_triggered = True
        self.alert_message = f"Step {skipped.id} ('{skipped.name}') was manually skipped."

    def reset(self):
        """Resets engine to beginning of experiment."""
        self.current_step_index = 0
        self.status = "INITIALIZED"
        self.consecutive_matches = 0
        self.alert_triggered = False
        self.alert_message = ""
        self.last_confirmed_event = None
        if self.steps:
            first_step = self.steps[0]
            self.guidance = f"Reset complete. Step 1: {first_step.name}"
            voice_service.speak(f"Experiment reset. {first_step.name}.")

    def jump_to_step(self, step_id: int):
        """Jumps directly to step ID (1-indexed)."""
        target_idx = step_id - 1
        if 0 <= target_idx < len(self.steps):
            self.current_step_index = target_idx
            self.consecutive_matches = 0
            self.status = "IN_PROGRESS"
            step = self.steps[target_idx]
            self.guidance = f"Step {step.id}: {step.name}"

    def get_state(self, last_action: str = "NONE", last_confidence: float = 0.0) -> SequenceValidationStateSchema:
        """Returns structured current state schema."""
        total = len(self.steps)
        current_step = self.steps[self.current_step_index] if total > 0 and self.current_step_index < total else None
        
        current_id = current_step.id if current_step else 0
        current_name = current_step.name if current_step else "N/A"
        expected_actions = current_step.expected_actions if current_step else []
        
        completion_pct = round((self.current_step_index / total) * 100.0, 1) if total > 0 else 0.0
        if self.status == "COMPLETED":
            completion_pct = 100.0

        return SequenceValidationStateSchema(
            status=self.status,
            current_step_id=current_id,
            total_steps=total,
            current_step_name=current_name,
            expected_actions=expected_actions,
            detected_action=last_action,
            confidence=last_confidence,
            alert_triggered=self.alert_triggered,
            alert_message=self.alert_message,
            guidance=self.guidance,
            completion_percentage=completion_pct,
            consecutive_matches=self.consecutive_matches,
            last_confirmed_event=self.last_confirmed_event
        )
