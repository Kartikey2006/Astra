export interface BoundingBox {
  label: string;
  confidence: number;
  box: [number, number, number, number]; // [x_min, y_min, x_max, y_max] normalized 0-1
  track_id?: number;
  velocity?: [number, number];
  is_stationary?: boolean;
  center?: [number, number];
  source?: string;
}

export interface PoseKeypoint {
  joint: string;
  x: number;
  y: number;
  visibility: number;
}

export interface HandObjectInteraction {
  hand: string;
  interacting_with: string | null;
  distance: number;
  relative_velocity?: number;
  is_contact?: boolean;
  is_overlapping?: boolean;
}

export interface PerceptionResult {
  person_detected: boolean;
  person_confidence?: number;
  person_box?: [number, number, number, number] | null;
  objects: BoundingBox[];
  pose_keypoints: PoseKeypoint[];
  interactions: HandObjectInteraction[];
  timestamp: string;
  pose_mode?: string;
  object_mode?: string;
  vision_mode?: string;
  gemini_status?: string;
  gemini_latency_ms?: number;
  gemini_fps?: number;
  gemini_model?: string;
  custom_object_model_loaded?: boolean;
  inference_fps?: number;
  inference_latency_ms?: number;
}

export interface ActionCandidate {
  action: string;
  score: number;
}

export interface HARPrediction {
  activity: string;
  confidence: number;
  raw_scores?: Record<string, number>;
  top_candidates?: ActionCandidate[];
  mode?: string;
  model?: string;
  training_data?: string;
  latency_ms?: number;
  is_mock: boolean;
  timestamp?: string;
  interaction_stage?: string;
  stage_matches?: number;
}

export interface SequenceValidationState {
  status: 'INITIALIZED' | 'IN_PROGRESS' | 'CORRECT_ACTION' | 'OUT_OF_SEQUENCE' | 'STEP_SKIPPED' | 'COMPLETED' | 'PAUSED';
  current_step_id: number;
  total_steps: number;
  current_step_name: string;
  expected_actions: string[];
  detected_action: string;
  confidence: number;
  alert_triggered: boolean;
  alert_message: string;
  guidance: string;
  completion_percentage: number;
  consecutive_matches: number;
  last_confirmed_event?: string | null;
}

export interface SystemTelemetry {
  experiment_id: string;
  fps: number;
  inference_fps?: number;
  latency_ms: number;
  sequence_state: SequenceValidationState;
  prediction: HARPrediction;
  perception: PerceptionResult;
  camera_active: boolean;
  mock_mode: boolean;
  cloud_verification_active?: boolean;
  timestamp: string;
}

export interface EventLogEntry {
  timestamp: string;
  experiment_id: string;
  step_id: number;
  step_name: string;
  expected_actions: string[];
  detected_activity: string;
  confidence: number;
  status: string;
  alert?: string | null;
}

export interface ExperimentStep {
  id: number;
  name: string;
  description: string;
  expected_actions: string[];
  duration_seconds?: number;
  required_objects?: string[];
}

export interface Experiment {
  experiment_id: string;
  name: string;
  description: string;
  version: string;
  author?: string;
  steps: ExperimentStep[];
}

export interface DatasetCaptureResponse {
  status: string;
  frame_id: string;
  image_filename: string;
  json_filename: string;
  objects_count: number;
  person_detected: boolean;
  timestamp: string;
}

export interface GeminiVerificationResponse {
  status: string;
  verified: boolean;
  explanation: string;
  detected_action?: string | null;
  confidence?: number | null;
  timestamp: string;
}
