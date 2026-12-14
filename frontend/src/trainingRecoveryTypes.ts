
export type RecoveryModel = "qwen" | "llm";

export type CheckpointType = "lora" | "pytorch";

export type TrainingSessionStatus =
  | "running"
  | "completed"
  | "failed"
  | "interrupted";

// ==========================================
// RECOVERY STATUS
// ==========================================

export interface RecoveryStatus {
  status: string;
  version: string;
  mode: string;
  automatic_resume: boolean;
  external_process_detection: boolean;
}

// ==========================================
// CHECKPOINT MANAGER
// ==========================================

export interface CheckpointInfo {
  model_name: string;
  path: string;
  step: number;
  size_mb: number;
  checkpoint_type: CheckpointType;
  complete: boolean;
  modified_at: number;
}

export interface CheckpointSummary {
  total_checkpoints: number;
  structurally_complete: number;
  unverified_or_incomplete: number;
  total_size_mb: number;
  models: string[];
  checkpoints: CheckpointInfo[];
}

// ==========================================
// CHECKPOINT VALIDATION
// ==========================================

export interface ValidationRequest {
  model_name: string;
  checkpoint_name: string;
}

export interface CheckpointValidationResult {
  path: string;
  checkpoint_type: string;
  valid: boolean;
  step: number;
  errors: string[];
  warnings: string[];
  metadata: Record<string, unknown>;
}

// ==========================================
// RECOVERY PLAN
// ==========================================

export interface RecoveryRequest {
  model: RecoveryModel;
  target_steps: number;
}

export interface RecoveryPlan {
  model_name: string;
  checkpoint: string;
  checkpoint_type: CheckpointType;
  current_step: number;
  target_steps: number;
  remaining_steps: number;
  progress: number;
  command: string[];
  warnings: string[];
  dry_run: boolean;
  training_started: boolean;
}

// ==========================================
// TRAINING SESSIONS
// ==========================================

export interface TrainingSession {
  id: string;
  model_name: string;
  checkpoint: string | null;
  status: TrainingSessionStatus;
  pid: number | null;
  current_step: number;
  target_steps: number;
  progress: number;
  remaining_steps: number;
  started_at: string;
  updated_at: string;
  finished_at: string | null;
  error: string | null;
}

export interface TrainingSessionSummary {
  total_sessions: number;
  running: number;
  completed: number;
  failed: number;
  interrupted: number;
  sessions: TrainingSession[];
}

export interface ActiveTrainingSession {
  active: boolean;
  session: TrainingSession | null;
  external_processes_checked: boolean;
}

// ==========================================
// DASHBOARD STATE
// ==========================================

export interface TrainingRecoveryState {
  status: RecoveryStatus | null;
  checkpoints: CheckpointSummary | null;
  sessions: TrainingSessionSummary | null;
  activeSession: ActiveTrainingSession | null;
  recoveryPlan: RecoveryPlan | null;
  validation: CheckpointValidationResult | null;
  loading: boolean;
  error: string | null;
}
