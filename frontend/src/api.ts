import type {
  RecoveryStatus,
  CheckpointInfo,
  CheckpointSummary,
  ValidationRequest,
  CheckpointValidationResult,
  RecoveryRequest,
  RecoveryPlan,
  TrainingSession,
  TrainingSessionSummary,
  ActiveTrainingSession,
} from './trainingRecoveryTypes'
import type {
  RagEvaluationReport,
  RagReportIndex,
} from './ragEvaluationTypes'
import type { EvaluationReport, EvaluationReportIndex, EvaluationValidation } from './evaluationTypes'
import type {
  ApiErrorPayload,
  AIProvider,
  AIProviderStatus,
  AIUsageSnapshot,
  Cifar10EvaluationResponse,
  DataRecord,
  DatasetValidationResponse,
  HealthResponse,
  GenerationRequest,
  GenerationStreamEvent,
  ModelExplanation,
  ModelVersion,
  PredictionResponse,
  LlmTrainingDashboard,
  Citation,
  RagStatus,
  TrainingJob,
  TrainingRequest,
  VisionPredictionResponse,
  VisionStatusResponse,
} from './types'
import type {
  TrainingMonitorStatus,
  ProcessMonitorResponse,
  GPUMonitorResponse,
  TrainingModelsResponse,
  TrainingMetrics,
  TrainingETA,
  TrainingModelSummary,
  TrainingMonitorSummary,
} from "./trainingMonitorTypes";


const API_REQUEST_TIMEOUT_MS = 12_000
const MODEL_DISCOVERY_TIMEOUT_MS = 15_000
const GENERATION_TIMEOUT_MS = 120_000

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

function createRequestTimeout(timeoutMs: number, parent?: AbortSignal) {
  const controller = new AbortController()
  let timedOut = false
  const abortFromParent = () => controller.abort(parent?.reason)

  if (parent?.aborted) {
    abortFromParent()
  } else {
    parent?.addEventListener('abort', abortFromParent, { once: true })
  }

  const timer = window.setTimeout(() => {
    timedOut = true
    controller.abort(new DOMException('The API request timed out.', 'TimeoutError'))
  }, timeoutMs)

  return {
    signal: controller.signal,
    get timedOut() {
      return timedOut
    },
    clear() {
      window.clearTimeout(timer)
      parent?.removeEventListener('abort', abortFromParent)
    },
  }
}

function timeoutError(timeoutMs: number): ApiError {
  return new ApiError(
    `The API did not respond within ${Math.ceil(timeoutMs / 1000)} seconds. Check that FastAPI is running, then retry.`,
    408,
  )
}

export interface LocalArtifact {
  path: string
  family: 'LLM' | 'LoRA' | 'Vision'
  model: string | null
  issue: string | null
  size_mb: number
}

export class NeuralForgeApi {
  localArtifacts(): Promise<LocalArtifact[]> {
    return this.request('/api/llm-training/registry')
  }

  private readonly baseUrl: string

  constructor(baseUrl = '') {
    this.baseUrl = baseUrl.trim().replace(/\/+$/, '')
  }

  health(): Promise<HealthResponse> {
    return this.request('/api/health')
  }

  evaluationReports(): Promise<EvaluationReportIndex> {
    return this.request('/api/evaluations/reports')
  }

  evaluationReport(id: string): Promise<EvaluationReport> {
    return this.request(`/api/evaluations/reports/${encodeURIComponent(id)}`)
  }

  evaluationValidation(): Promise<EvaluationValidation> {
    return this.request('/api/evaluations/validation')
  }

  ragEvaluationReports(): Promise<RagReportIndex> {
    return this.request('/api/rag-evaluation/reports')
  }

  ragEvaluationReport(id: string): Promise<RagEvaluationReport> {
    return this.request(`/api/rag-evaluation/reports/${encodeURIComponent(id)}`)
  }

  runRagEvaluation(topK = 3): Promise<RagEvaluationReport> {
    return this.request('/api/rag-evaluation/run', {
      method: 'POST',
      body: JSON.stringify({ top_k: topK }),
    }, 120_000)
  }

  // Training Recovery API
  recoveryStatus(): Promise<RecoveryStatus> {
    return this.request('/api/training-recovery/status')
  }

  recoveryCheckpoints(): Promise<CheckpointSummary> {
    return this.request('/api/training-recovery/checkpoints')
  }

  recoveryLatestCheckpoint(modelName: string): Promise<CheckpointInfo> {
    return this.request(`/api/training-recovery/checkpoints/${encodeURIComponent(modelName)}/latest`)
  }

  recoveryValidate(payload: ValidationRequest): Promise<CheckpointValidationResult> {
    return this.request('/api/training-recovery/validate', {
      method: 'POST',
      body: JSON.stringify(payload),
    }, 120_000)
  }

  recoveryCreatePlan(payload: RecoveryRequest): Promise<RecoveryPlan> {
    return this.request('/api/training-recovery/plan', {
      method: 'POST',
      body: JSON.stringify(payload),
    }, 120_000)
  }

  recoverySessions(): Promise<TrainingSessionSummary> {
    return this.request('/api/training-recovery/sessions')
  }

  recoveryActiveSession(): Promise<ActiveTrainingSession> {
    return this.request('/api/training-recovery/sessions/active')
  }

  recoverySession(sessionId: string): Promise<TrainingSession> {
    return this.request(`/api/training-recovery/sessions/${encodeURIComponent(sessionId)}`)
  }

  // Training Monitor API
  trainingMonitorStatus(): Promise<TrainingMonitorStatus> {
    return this.request('/api/training-monitor/status')
  }

  trainingMonitorProcesses(): Promise<ProcessMonitorResponse> {
    return this.request('/api/training-monitor/processes')
  }

  trainingMonitorGPU(): Promise<GPUMonitorResponse> {
    return this.request('/api/training-monitor/gpu')
  }

  trainingMonitorModels(): Promise<TrainingModelsResponse> {
    return this.request('/api/training-monitor/models')
  }

  trainingMonitorMetrics(modelName: string): Promise<TrainingMetrics> {
    return this.request(`/api/training-monitor/metrics/${encodeURIComponent(modelName)}`)
  }

  trainingMonitorETA(modelName: string): Promise<TrainingETA> {
    return this.request(`/api/training-monitor/eta/${encodeURIComponent(modelName)}`)
  }

  trainingMonitorModel(modelName: string): Promise<TrainingModelSummary> {
    return this.request(`/api/training-monitor/model/${encodeURIComponent(modelName)}`)
  }

  trainingMonitorSummary(modelName = 'qwen25_1_5b_lora_v2'): Promise<TrainingMonitorSummary> {
    const params = new URLSearchParams({ model_name: modelName })
    return this.request(`/api/training-monitor/summary?${params.toString()}`)
  }

  aiProviders(): Promise<AIProviderStatus[]> {
    return this.request('/api/ai/providers')
  }

  aiModels(provider: AIProvider): Promise<string[]> {
    return this.request(
      `/api/ai/providers/${encodeURIComponent(provider)}/models`,
      {},
      MODEL_DISCOVERY_TIMEOUT_MS,
    )
  }

  aiUsage(): Promise<AIUsageSnapshot> {
    return this.request('/api/ai/usage')
  }

  uploadKnowledge(file: File): Promise<{ indexed: number }> {
    const body = new FormData()
    body.append('file', file)
    return this.request('/api/ai/rag/upload', { method: 'POST', body }, 300_000)
  }

  removeKnowledge(id: number): Promise<{ deleted: number }> {
    return this.request('/api/ai/rag/documents/' + id, { method: 'DELETE' })
  }

  searchKnowledge(query: string): Promise<{ sources: Citation[] }> {
    return this.request('/api/ai/rag/search', { method: 'POST', body: JSON.stringify({ query }) }, 30_000)
  }

  ragStatus(): Promise<RagStatus> {
    return this.request('/api/ai/rag/status')
  }

  ragAsk(payload: {
    query: string
    provider: AIProvider
    model: string
    max_tokens?: number
    top_k?: number
  }): Promise<Record<string, unknown>> {
    return this.request('/api/ai/rag/ask', {
      method: 'POST',
      body: JSON.stringify(payload),
    })
  }

  llmTrainingDashboard(): Promise<LlmTrainingDashboard> {
    return this.request('/api/llm-training/dashboard')
  }

  llmTrainingStatus(runId = 'llm_v3'): Promise<Record<string, unknown>> {
    return this.request(
      `/api/llm-training/status?run_id=${encodeURIComponent(runId)}`,
    )
  }

  llmTrainingVerify(checkpoint = 'models/llm_v3/best.pt'): Promise<Record<string, unknown>> {
    return this.request(
      `/api/llm-training/verify?checkpoint=${encodeURIComponent(checkpoint)}`,
    )
  }

  async streamGeneration(
    payload: GenerationRequest,
    signal: AbortSignal,
    onEvent: (event: GenerationStreamEvent) => void,
  ): Promise<void> {
    const timeout = createRequestTimeout(GENERATION_TIMEOUT_MS, signal)
    let response: Response
    let reader: ReadableStreamDefaultReader<Uint8Array> | null = null
    try {
      try {
        response = await fetch(`${this.baseUrl}/api/ai/stream`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
          signal: timeout.signal,
        })
      } catch {
        if (timeout.timedOut) throw timeoutError(GENERATION_TIMEOUT_MS)
        if (signal.aborted) throw new DOMException('Generation stopped.', 'AbortError')
        throw new ApiError('Could not connect to NeuralForge API.', 0)
      }
      if (!response.ok) {
        let message: string
        try {
          message = formatApiError(
            (await response.json()) as ApiErrorPayload,
            response.status,
          )
        } catch {
          if (timeout.timedOut) throw timeoutError(GENERATION_TIMEOUT_MS)
          message = `Request failed with status ${response.status}.`
        }
        throw new ApiError(message, response.status)
      }
      if (!response.body) {
        throw new ApiError('The API returned an empty stream.', response.status)
      }

      reader = response.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      let streamCompleted = false

      const dispatch = (block: string) => {
        let eventName = 'message'
        const data: string[] = []
        for (const line of block.split(/\r?\n/)) {
          if (!line || line.startsWith(':')) continue
          const separator = line.indexOf(':')
          const field = separator < 0 ? line : line.slice(0, separator)
          const value =
            separator < 0 ? '' : line.slice(separator + 1).replace(/^ /, '')
          if (field === 'event') eventName = value
          if (field === 'data') data.push(value)
        }
        if (eventName === 'done') {
          streamCompleted = true
          return
        }
        if (data.length === 0) return

        let parsed: unknown
        try {
          parsed = JSON.parse(data.join('\n'))
        } catch {
          throw new ApiError(
            'The API returned an invalid streaming event.',
            response.status,
          )
        }

        if (eventName === 'error') {
          const payload = parsed as { detail?: unknown; status?: unknown }
          const message =
            typeof payload.detail === 'string'
              ? payload.detail
              : 'Text generation failed.'
          const status =
            typeof payload.status === 'number' ? payload.status : response.status
          throw new ApiError(message, status)
        }
        if (
          typeof parsed !== 'object' ||
          parsed === null ||
          !('type' in parsed) ||
          !['text', 'snapshot', 'usage', 'sources'].includes(String(parsed.type))
        ) {
          throw new ApiError(
            'The API returned an unsupported streaming event.',
            response.status,
          )
        }
        onEvent(parsed as GenerationStreamEvent)
      }

      while (true) {
        const { done, value } = await reader.read()
        buffer += decoder.decode(value, { stream: !done })
        let match = /\r?\n\r?\n/.exec(buffer)
        while (match) {
          dispatch(buffer.slice(0, match.index))
          buffer = buffer.slice(match.index + match[0].length)
          if (streamCompleted) break
          match = /\r?\n\r?\n/.exec(buffer)
        }
        if (streamCompleted) break
        if (done) break
      }
      if (!streamCompleted && buffer.trim()) dispatch(buffer)
      if (!streamCompleted) {
        throw new ApiError(
          'The response stream ended before generation completed. Retry the request.',
          0,
        )
      }
    } catch (error) {
      if (timeout.timedOut) throw timeoutError(GENERATION_TIMEOUT_MS)
      if (signal.aborted) throw error
      if (error instanceof ApiError) throw error
      throw new ApiError('The response stream was interrupted. Retry the request.', 0)
    } finally {
      timeout.clear()
      try { await reader?.cancel() } catch { /* Preserve the original stream error. */ }
      reader?.releaseLock()
    }
  }

  listModels(): Promise<ModelVersion[]> {
    return this.request('/api/models')
  }

  listVersions(name: string): Promise<ModelVersion[]> {
    return this.request(`/api/models/${encodeURIComponent(name)}/versions`)
  }

  model(name: string, version: number): Promise<ModelVersion> {
    return this.request(
      `/api/models/${encodeURIComponent(name)}/versions/${version}`,
    )
  }

  validateDataset(
    target: string,
    records: DataRecord[],
  ): Promise<DatasetValidationResponse> {
    return this.request('/api/datasets/validate', {
      method: 'POST',
      body: JSON.stringify({ target, records }),
    })
  }

  train(payload: TrainingRequest): Promise<ModelVersion> {
    return this.request('/api/train', {
      method: 'POST',
      body: JSON.stringify(payload),
    })
  }

  startTraining(payload: TrainingRequest): Promise<TrainingJob> {
    return this.request('/api/training-jobs', {
      method: 'POST',
      body: JSON.stringify(payload),
    })
  }

  trainingJob(jobId: string): Promise<TrainingJob> {
    return this.request(`/api/training-jobs/${encodeURIComponent(jobId)}`)
  }

  explain(
    modelName: string,
    records: DataRecord[],
    version?: number,
  ): Promise<ModelExplanation> {
    return this.request(
      `/api/models/${encodeURIComponent(modelName)}/explain`,
      {
        method: 'POST',
        body: JSON.stringify({ records, ...(version === undefined ? {} : { version }) }),
      },
    )
  }

  predict(
    modelName: string,
    version: number | undefined,
    records: DataRecord[],
  ): Promise<PredictionResponse> {
    return this.request('/api/predict', {
      method: 'POST',
      body: JSON.stringify({
        model_name: modelName,
        ...(version === undefined ? {} : { version }),
        records,
      }),
    })
  }

  visionStatus(): Promise<VisionStatusResponse> {
    return this.request('/api/vision/status')
  }

  predictVision(file: File): Promise<VisionPredictionResponse> {
    const body = new FormData()
    body.append('file', file)
    return this.request('/api/vision/predict', {
      method: 'POST',
      body,
    })
  }

  cifar10Status(): Promise<VisionStatusResponse> {
    return this.request('/api/vision/cifar10/status')
  }

  predictCifar10(file: File): Promise<VisionPredictionResponse> {
    const body = new FormData()
    body.append('file', file)
    return this.request('/api/vision/cifar10/predict', {
      method: 'POST',
      body,
    })
  }

  cifar10Evaluation(): Promise<Cifar10EvaluationResponse> {
    return this.request('/api/vision/cifar10/evaluate')
  }

  transferStatus(): Promise<VisionStatusResponse> {
    return this.request('/api/vision/transfer/status')
  }

  predictTransfer(file: File): Promise<VisionPredictionResponse> {
    const body = new FormData()
    body.append('file', file)
    return this.request('/api/vision/transfer/predict', {
      method: 'POST',
      body,
    })
  }

  transferEvaluation(): Promise<Cifar10EvaluationResponse> {
    return this.request('/api/vision/transfer/evaluate')
  }

  private async request<T>(
    path: string,
    init: RequestInit = {},
    timeoutMs = API_REQUEST_TIMEOUT_MS,
  ): Promise<T> {
    const timeout = createRequestTimeout(timeoutMs, init.signal ?? undefined)
    try {
      let response: Response
      try {
        const isFormData =
          typeof FormData !== 'undefined' && init.body instanceof FormData
        response = await fetch(`${this.baseUrl}${path}`, {
          ...init,
          headers: {
            ...(init.body && !isFormData
              ? { 'Content-Type': 'application/json' }
              : {}),
            ...init.headers,
          },
          signal: timeout.signal,
        })
      } catch (error) {
        if (timeout.timedOut) throw timeoutError(timeoutMs)
        if (init.signal?.aborted) throw error
        const message =
          error instanceof Error ? error.message : 'Network request failed.'
        throw new ApiError(`Could not connect to NeuralForge API. ${message}`, 0)
      }

      if (!response.ok) {
        let message: string
        try {
          const payload = (await response.json()) as ApiErrorPayload
          message = formatApiError(payload, response.status)
        } catch {
          if (timeout.timedOut) throw timeoutError(timeoutMs)
          message = `Request failed with status ${response.status}.`
        }
        throw new ApiError(message, response.status)
      }

      try {
        return (await response.json()) as T
      } catch {
        if (timeout.timedOut) throw timeoutError(timeoutMs)
        throw new ApiError('The API returned an invalid JSON response.', response.status)
      }
    } finally {
      timeout.clear()
    }
  }
}

function formatApiError(payload: ApiErrorPayload, status: number): string {
  const detail = payload.detail
  if (typeof detail === 'string') {
    return detail
  }
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        const location = item.loc?.join('.')
        return location ? `${location}: ${item.msg ?? 'Invalid value'}` : item.msg
      })
      .filter((message): message is string => Boolean(message))
      .join(' · ')
  }
  return `Request failed with status ${status}.`
}
