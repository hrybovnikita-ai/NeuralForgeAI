// NeuralForge AI — Training Monitor Types

export type MonitorStatus =
  | "online"
  | "offline"
  | "degraded"
  | "partial"
  | "unavailable"
  | "error"
  | "target_reached";

// ==========================================
// BASE RESPONSE
// ==========================================

export interface MonitorResponse {
  status: MonitorStatus;
  version?: string;
  mode?: string;
  checked_at?: string;
  error?: string;
  error_type?: string;
  warnings?: string[];
}

// ==========================================
// HEALTH & CAPABILITIES
// ==========================================

export interface MonitorCapabilities {
  process_monitoring: boolean;
  gpu_monitoring: boolean;
  checkpoint_metrics: boolean;
  eta_estimation: boolean;
  live_step_tracking: boolean;
  automatic_training: boolean;
  process_termination: boolean;
  automatic_recovery: boolean;
}

export interface TrainingMonitorStatus
  extends MonitorResponse {
  service: string;
  capabilities: MonitorCapabilities;
}

// ==========================================
// PROCESS MONITOR
// ==========================================

export interface TrainingProcess {
  pid: number;
  parent_pid: number;
  model_name: string;
  training_module: string;
  status: string;
  command: string[];
  working_directory: string | null;
  started_at: string;
  elapsed_seconds: number;
  cpu_percent: number | null;
  memory_mb: number;
  target_steps: number | null;
  output_directory: string | null;
  resume_checkpoint: string | null;
  device: string | null;
}

export interface ProcessMonitorResponse
  extends MonitorResponse {
  active_training_processes?: number;
  training_detected?: boolean;
  total_memory_mb?: number;
  models?: string[];
  processes?: TrainingProcess[];
}

// ==========================================
// GPU MONITOR
// ==========================================

export interface GPUInfo {
  index: number;
  name: string;
  uuid: string;
  temperature_c: number | null;
  gpu_utilization: number | null;
  memory_utilization: number | null;
  memory_total_mb: number | null;
  memory_used_mb: number | null;
  memory_free_mb: number | null;
  memory_percent: number | null;
  power_draw_w: number | null;
  power_limit_w: number | null;
  fan_speed_percent: number | null;
  graphics_clock_mhz: number | null;
  memory_clock_mhz: number | null;
}

export interface GPUMonitorResponse
  extends MonitorResponse {
  provider?: string;
  driver_version?: string | null;
  gpu_count?: number;
  gpus?: GPUInfo[];
  errors?: string[];
}

// ==========================================
// TRAINING HISTORY
// ==========================================

export interface TrainingHistoryPoint {
  step: number | null;
  epoch: number | null;
  loss: number | null;
  eval_loss: number | null;
  learning_rate: number | null;
  grad_norm: number | null;
  token_accuracy: number | null;
  eval_token_accuracy: number | null;
}

// ==========================================
// MODEL METRICS
// ==========================================

export interface TrainingMetrics
  extends MonitorResponse {
  model_name?: string;
  source?: string;
  checkpoint?: string | null;
  checkpoint_updated_at?: string | null;
  global_step?: number | null;
  max_steps?: number | null;
  remaining_steps?: number | null;
  progress?: number | null;
  epoch?: number | null;
  training_loss?: number | null;
  validation_loss?: number | null;
  learning_rate?: number | null;
  grad_norm?: number | null;
  token_accuracy?: number | null;
  eval_token_accuracy?: number | null;
  best_metric?: number | null;
  best_checkpoint?: string | null;
  history?: TrainingHistoryPoint[];
}

// ==========================================
// ETA CALCULATOR
// ==========================================

export interface TrainingETA
  extends MonitorResponse {
  model_name?: string;
  current_step?: number | null;
  target_steps?: number | null;
  remaining_steps?: number | null;
  progress?: number | null;
  seconds_per_step?: number | null;
  steps_per_second?: number | null;
  steps_per_minute?: number | null;
  estimated_remaining_seconds?: number | null;
  estimated_remaining_time?: string | null;
  estimated_completion_at?: string | null;
  checkpoint_samples?: number;
  source?: string;
}

// ==========================================
// AVAILABLE MODELS
// ==========================================

export interface TrainingModelsResponse
  extends MonitorResponse {
  total_models?: number;
  models?: TrainingMetrics[];
}

// ==========================================
// MODEL SUMMARY
// ==========================================

export interface TrainingModelSummary
  extends MonitorResponse {
  model_name: string;
  metrics: TrainingMetrics;
  eta: TrainingETA;
  failed_components: string[];
}

// ==========================================
// MONITOR SAFETY
// ==========================================

export interface MonitorSafety {
  read_only: boolean;
  training_started: boolean;
  processes_modified: boolean;
  model_weights_loaded: boolean;
}

// ==========================================
// FULL MONITOR SUMMARY
// ==========================================

export interface TrainingMonitorSummary
  extends MonitorResponse {
  service: string;
  selected_model: string;
  processes: ProcessMonitorResponse;
  gpu: GPUMonitorResponse;
  model: TrainingModelSummary;
  failed_components: string[];
  safety: MonitorSafety;
}

// ==========================================
// FRONTEND STATE
// ==========================================

export interface TrainingMonitorState {
  status: TrainingMonitorStatus | null;
  summary: TrainingMonitorSummary | null;
  models: TrainingMetrics[];
  selectedModel: string;
  loading: boolean;
  refreshing: boolean;
  autoRefresh: boolean;
  refreshInterval: number;
  lastUpdated: string | null;
  error: string | null;
}
