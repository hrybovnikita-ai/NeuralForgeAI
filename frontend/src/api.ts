import type {
  ApiErrorPayload,
  Cifar10EvaluationResponse,
  DataRecord,
  DatasetValidationResponse,
  HealthResponse,
  ModelExplanation,
  ModelVersion,
  PredictionResponse,
  TrainingJob,
  TrainingRequest,
  VisionPredictionResponse,
  VisionStatusResponse,
} from './types'

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

export class NeuralForgeApi {
  private readonly baseUrl: string

  constructor(baseUrl = '') {
    this.baseUrl = baseUrl.trim().replace(/\/+$/, '')
  }

  health(): Promise<HealthResponse> {
    return this.request('/api/health')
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
  ): Promise<T> {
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
      })
    } catch (error) {
      const message =
        error instanceof Error ? error.message : 'Network request failed.'
      throw new ApiError(
        `Could not connect to NeuralForge API. ${message}`,
        0,
      )
    }

    if (!response.ok) {
      let message: string
      try {
        const payload = (await response.json()) as ApiErrorPayload
        message = formatApiError(payload, response.status)
      } catch {
        message = `Request failed with status ${response.status}.`
      }
      throw new ApiError(message, response.status)
    }

    return (await response.json()) as T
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
