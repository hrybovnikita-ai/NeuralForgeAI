export type Algorithm =
  | 'random_forest'
  | 'isolation_forest'
  | 'xgboost'
  | 'neural_network'
  | 'pytorch_mlp'
  | 'lstm'
  | 'autoencoder'
export type LossFunction = 'cross_entropy' | 'bce_with_logits'
export type PageId =
  | 'evaluation'
  | 'rag-evaluation'
  | 'overview'
  | 'chat-studio'
  | 'knowledge'
  | 'datasets'
  | 'model-studio'
  | 'training-studio'
  | 'playground'
  | 'training-recovery'
  | 'training-monitor'
  | 'inference'
  | 'vision-studio'
  | 'registry'
  | 'history'
  | 'network'
  | 'health'
  | 'settings'

export type DataValue = string | number | boolean | null
export type DataRecord = Record<string, DataValue>

export interface DatasetSummary {
  name: string
  target: string
  records: DataRecord[]
  rows: number
  features: string[]
  classes: string[]
}

export interface DatasetValidationResponse {
  valid: boolean
  rows: number
  feature_count: number
  features: string[]
  classes: string[]
}

export interface ModelMetrics {
  accuracy: number
  loss: number
  precision: number
  recall: number
  f1_score: number
}

export interface NetworkLayer {
  input_units: number
  hidden_units: number
  output_units: number
  loss_function?: LossFunction
  sequence_length?: number | null
}

export interface ModelVersion {
  id: string
  name: string
  version: number
  algorithm: Algorithm
  created_at: string
  metrics: ModelMetrics
  features: string[]
  classes: string[]
  architecture?: NetworkLayer | null
  mlflow_run_id?: string
  tracking_uri?: string
  training_parameters?: Record<string, string | number | boolean | null>
  checkpoint_available?: boolean
}

export interface HealthResponse {
  status: string
  ai_engine: string
}

export interface TrainingRequest {
  model_name: string
  target: string
  records: DataRecord[]
  algorithm: Algorithm
  test_size: number
  random_state: number
  n_estimators: number
  max_depth: number | null
  epochs: number
  batch_size: number
  learning_rate: number
  hidden_units: number
  loss_function: LossFunction
  device: 'auto' | 'cpu' | 'cuda'
  early_stopping_patience: number
  sequence_length: number
  contamination: number
  anomaly_class?: string
  tune: boolean
  tuning_trials: number
}

export interface TrainingHistoryPoint extends Partial<ModelMetrics> {
  step: number
}

export interface TrainingJob {
  id: string
  status: 'queued' | 'running' | 'completed' | 'failed'
  stage: string
  progress: number
  message: string
  metrics: Partial<ModelMetrics> | null
  history: TrainingHistoryPoint[]
  result: ModelVersion | null
  error: string | null
  checkpoint_available: boolean
  created_at: string
}

export interface ModelExplanation {
  model_id: string
  explainer: string
  sample_count: number
  features: Array<{ feature: string; mean_absolute_shap: number }>
}

export interface PredictionResponse {
  model_id: string
  predictions: string[]
}

export interface VisionStatusResponse {
  status: string
  model: string
  framework: string
  device: string
  classes: number
  input_size: number[]
  available?: boolean
  class_names?: string[]
}

export interface VisionPredictionResponse {
  model: string
  filename: string | null
  prediction: number
  class_name?: string
  confidence: number
  probabilities: Record<string, number>
}

export interface Cifar10EvaluationResponse {
  samples: number
  accuracy: number
  precision: number
  recall: number
  f1_score: number
  average: 'macro'
  per_class: Record<
    string,
    { precision: number; recall: number; f1_score: number; support: number }
  >
  confusion_matrix: number[][]
}

export interface ApiErrorPayload {
  detail?: string | Array<{ loc?: Array<string | number>; msg?: string }>
}

export type AIProvider = 'gemini' | 'openai' | 'local'

export interface AIProviderStatus {
  id: AIProvider
  configured: boolean
}

export interface TokenUsage {
  input_tokens: number | null
  output_tokens: number | null
  total_tokens: number | null
  thoughts_tokens?: number | null
}

export interface ProviderUsageTotals {
  requests: number
  input_tokens: number
  output_tokens: number
  thoughts_tokens?: number
  total_tokens: number
}

export type AIUsageSnapshot = Partial<Record<AIProvider, ProviderUsageTotals>>

export interface GenerationRequest {
  provider: AIProvider
  model: string
  prompt: string
  max_tokens: number
  use_rag?: boolean
}

export interface Citation {
  id: number
  document_id: number
  source: string
  location: string
  score: number
  text: string
}

export interface RagStatus {
  chunks: number
  items: Array<{ id: number; source: string; created: string; characters: number; chunks: number }>
  documents: number
  embedding_model: string
  seeded: boolean
}

export interface LlmTrainingMetrics {
  step?: number | null
  max_steps?: number | null
  progress?: number | null
  train_loss?: number | null
  val_loss?: number | null
  perplexity?: number | null
  tokens_per_sec?: number | null
  eta_sec?: number | null
  eta_human?: string | null
  vram_gb?: number | null
  gpu_utilization_pct?: number | null
}

export interface LlmCheckpointInfo {
  path: string
  absolute: string
  size_mb: number
  modified: number
  step?: number | null
  best_val_loss?: number | null
  dataset_fingerprint?: string | null
  tokenizer_fingerprint?: string | null
  summary?: Record<string, unknown> | null
  load_error?: string
}

export interface LlmTrainingDashboard {
  gpu: Record<string, unknown>
  active_training: { active: boolean; processes: Array<Record<string, unknown>> }
  can_start_gpu_job: boolean
  runs: Array<{
    run_id: string
    metrics: LlmTrainingMetrics
    history: Array<Record<string, unknown>>
    summary?: Record<string, unknown> | null
    live?: Record<string, unknown>
  }>
  checkpoints: LlmCheckpointInfo[]
  corpus?: Record<string, unknown>
}

export interface GenerationStreamEvent {
  provider?: AIProvider
  model?: string
  type: 'text' | 'snapshot' | 'usage' | 'sources'
  sources?: Citation[]
  text?: string
  usage?: TokenUsage
  finish_reason?: string | null
  truncated?: boolean
}
