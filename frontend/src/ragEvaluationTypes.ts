export interface RagMetrics {
  queries: number
  precision: number
  recall: number
  mrr: number
  ndcg: number
  hit_rate: number
  avg_latency_ms: number
}

export interface RagEvaluationResult {
  id: string
  query: string
  language: string
  expected: string[]
  retrieved: string[]
  latency_ms: number
  precision: number
  recall: number
  reciprocal_rank: number
  ndcg: number
  hit_rate: number
}

export interface RagEvaluationReport {
  created_at: string
  top_k: number
  summary: RagMetrics
  languages: Record<string, RagMetrics>
  results: RagEvaluationResult[]
}

export interface RagReportItem {
  id: string
  created_at: string
  top_k: number
  summary: RagMetrics
}

export interface RagReportIndex {
  total: number
  reports: RagReportItem[]
}
