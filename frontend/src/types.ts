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
  | 'overview'
  | 'datasets'
  | 'model-studio'
  | 'training-studio'
  | 'playground'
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
