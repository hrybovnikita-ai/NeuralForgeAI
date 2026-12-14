export interface EvaluationMetrics {
  count: number
  accuracy: number | null
  token_accuracy: number | null
  loss: number | null
  perplexity: number | null
  latency_mean_seconds: number | null
  latency_p95_seconds: number | null
  tokens_per_second: number | null
}
export interface EvaluationReport {
  id: string
  created_at: string
  status: string
  error?: string
  dataset: { count: number; sha256: string; duplicate_prompt_rows: number; duplicate_template_rows: number }
  generation: { seed: number; max_new_tokens: number; device: string }
  limitations: string[]
  models: {
    name: string
    metrics: EvaluationMetrics
    languages: Record<string, EvaluationMetrics>
    benchmarks: { metrics: EvaluationMetrics }
    hallucination: { count: number; heuristic_rate: number }
  }[]
}
export interface EvaluationValidation {
  ready: boolean
  dataset: { count?: number; error?: string; duplicate_prompt_rows?: number; duplicate_template_rows?: number; overlap?: Record<string, { available: boolean; prompt_overlap_rows?: number; template_overlap_rows?: number }> }
  checkpoints: Record<string, { valid: boolean; errors: string[] }>
}
export interface EvaluationReportIndex {
  reports: { id: string; created_at: string; status: string; model_count: number }[]
  unreadable: string[]
}
