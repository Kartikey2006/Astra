import pytest
from app.experiment.sequence_engine import SequenceValidationEngine

@pytest.fixture
def sample_exp_data():
    return {
        "experiment_id": "TEST_EXP_01",
        "name": "Test Experiment",
        "description": "Validation test experiment",
        "version": "1.0.0",
        "steps": [
            {
                "id": 1,
                "name": "Step 1 - Sterilize",
                "description": "Sterilize area",
                "expected_actions": ["STERILIZE_SURFACE"]
            },
            {
                "id": 2,
                "name": "Step 2 - Pipette",
                "description": "Pipette liquid",
                "expected_actions": ["PIPETTE_LIQUID"]
            },
            {
                "id": 3,
                "name": "Step 3 - Centrifuge",
                "description": "Place in centrifuge",
                "expected_actions": ["PLACE_IN_CENTRIFUGE"]
            }
        ]
    }

def test_initialization(sample_exp_data):
    engine = SequenceValidationEngine(confidence_threshold=0.70, confirmation_frames=3)
    engine.load_experiment(sample_exp_data)
    state = engine.get_state()

    assert state.status == "INITIALIZED"
    assert state.current_step_id == 1
    assert state.total_steps == 3
    assert state.expected_actions == ["STERILIZE_SURFACE"]
    assert state.completion_percentage == 0.0

def test_temporal_confirmation_and_advancement(sample_exp_data):
    engine = SequenceValidationEngine(confidence_threshold=0.70, confirmation_frames=3)
    engine.load_experiment(sample_exp_data)

    # Frame 1: correct action
    state = engine.update("STERILIZE_SURFACE", 0.90)
    assert state.consecutive_matches == 1
    assert state.current_step_id == 1  # Not advanced yet

    # Frame 2: correct action
    state = engine.update("STERILIZE_SURFACE", 0.95)
    assert state.consecutive_matches == 2
    assert state.current_step_id == 1

    # Frame 3: correct action (reaches confirmation threshold of 3)
    state = engine.update("STERILIZE_SURFACE", 0.92)
    assert state.current_step_id == 2  # Advanced to step 2!
    assert state.expected_actions == ["PIPETTE_LIQUID"]

def test_low_confidence_filtering(sample_exp_data):
    engine = SequenceValidationEngine(confidence_threshold=0.70, confirmation_frames=3)
    engine.load_experiment(sample_exp_data)

    # Low confidence frame should be ignored
    state = engine.update("STERILIZE_SURFACE", 0.40)
    assert state.consecutive_matches == 0
    assert state.current_step_id == 1

def test_out_of_sequence_detection(sample_exp_data):
    engine = SequenceValidationEngine(confidence_threshold=0.70, confirmation_frames=3)
    engine.load_experiment(sample_exp_data)

    # Action from step 3 detected while at step 1
    state = engine.update("PLACE_IN_CENTRIFUGE", 0.90)
    assert state.status == "STEP_SKIPPED"
    assert state.alert_triggered == True
    assert "Procedural violation" in state.alert_message

def test_skip_step_and_completion(sample_exp_data):
    engine = SequenceValidationEngine(confidence_threshold=0.70, confirmation_frames=1)
    engine.load_experiment(sample_exp_data)

    engine.update("STERILIZE_SURFACE", 0.90)
    assert engine.current_step_index == 1

    engine.update("PIPETTE_LIQUID", 0.90)
    assert engine.current_step_index == 2

    engine.update("PLACE_IN_CENTRIFUGE", 0.90)
    assert engine.status == "COMPLETED"
    assert engine.get_state().completion_percentage == 100.0
