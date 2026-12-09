import { useState } from 'react'
import { AlertCircle, ArrowRight, Beaker, Check, LoaderCircle } from 'lucide-react'
import type {
  DataRecord,
  DatasetSummary,
  ModelVersion,
  PredictionResponse,
} from '../types'
import { NeuralForgeApi } from '../api'
import {
  ActionButton,
  EmptyState,
  PageHeader,
  Panel,
  StatusChip,
} from './ui'

interface PredictionPlaygroundProps {
  api: NeuralForgeApi
  models: ModelVersion[]
  dataset: DatasetSummary | null
}

function isDataRecord(value: unknown): value is DataRecord {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }
  return Object.values(value).every(
    (item) =>
      item === null ||
      typeof item === 'string' ||
      typeof item === 'number' ||
      typeof item === 'boolean',
  )
}

export function PredictionPlayground({
  api,
  models,
  dataset,
}: PredictionPlaygroundProps) {
  const [selectedId, setSelectedId] = useState('')
  const selected = models.find((model) => model.id === selectedId) ?? models[0]
  const [rawRecords, setRawRecords] = useState('[]')
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const insertDatasetSample = () => {
    if (!selected || !dataset) return
    const sample = dataset.records[0]
    const record = Object.fromEntries(
      selected.features.map((feature) => [feature, sample?.[feature] ?? null]),
    )
    setRawRecords(JSON.stringify([record], null, 2))
    setError('')
  }

  const runPrediction = async () => {
    if (!selected) return
    setLoading(true)
    setError('')
    setPrediction(null)
    try {
      const parsed: unknown = JSON.parse(rawRecords)
      if (!Array.isArray(parsed) || parsed.length === 0 || !parsed.every(isDataRecord)) {
        throw new Error(
          'Provide a JSON array containing one or more feature objects with scalar values.',
        )
      }
      const result = await api.predict(
        selected.name,
        selected.version,
        parsed,
      )
      setPrediction(result)
    } catch (predictionError) {
      setError(
        predictionError instanceof Error
          ? predictionError.message
          : 'Prediction failed.',
      )
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="page-stack">
      <PageHeader
        description="Send feature records to a saved local model and inspect its real predictions."
        eyebrow="INFERENCE"
        title="Prediction playground"
        action={
          selected && (
            <StatusChip tone="purple">
              {selected.name} · v{selected.version}
            </StatusChip>
          )
        }
      />
      {models.length === 0 ? (
        <Panel title="Inference workspace">
          <EmptyState
            description="Train a model first. The playground loads only versions returned by the backend."
            icon={Beaker}
            title="No prediction model available"
          />
        </Panel>
      ) : (
        <div className="two-column-layout playground-layout">
          <Panel
            description="The prediction request uses the selected backend model version."
            title="Request"
          >
            <label className="form-field" htmlFor="prediction-model">
              <span>Model version</span>
              <select
                id="prediction-model"
                onChange={(event) => setSelectedId(event.currentTarget.value)}
                value={selected?.id}
              >
                {models.map((model) => (
                  <option key={model.id} value={model.id}>
                    {model.name} · v{model.version} · {model.algorithm}
                  </option>
                ))}
              </select>
            </label>
            <div className="field-label-row">
              <label className="field-label" htmlFor="prediction-json">
                Feature records · JSON array
              </label>
              {dataset && (
                <button
                  className="text-button small-text-button"
                  onClick={insertDatasetSample}
                  type="button"
                >
                  Use active dataset row
                </button>
              )}
            </div>
            <textarea
              aria-describedby="prediction-format-help"
              className="code-editor"
              id="prediction-json"
              onChange={(event) => {
                setRawRecords(event.currentTarget.value)
                setPrediction(null)
              }}
              spellCheck={false}
              value={rawRecords}
            />
            <p className="field-help" id="prediction-format-help">
              Include model features: {selected?.features.join(', ')}
            </p>
            <div className="prediction-actions">
              <ActionButton
                disabled={loading || !selected}
                icon={loading ? LoaderCircle : ArrowRight}
                onClick={() => void runPrediction()}
              >
                {loading ? 'Predicting…' : 'Run prediction'}
              </ActionButton>
            </div>
            {error && (
              <div className="error-message" role="alert">
                <AlertCircle size={16} />
                <span>{error}</span>
              </div>
            )}
          </Panel>
          <Panel
            description="Output returned by POST /api/predict"
            title="Prediction result"
          >
            {prediction ? (
              <div aria-live="polite" className="prediction-result">
                <div className="prediction-result-heading">
                  <span className="result-check">
                    <Check size={18} />
                  </span>
                  <div>
                    <strong>Prediction complete</strong>
                    <span>{prediction.model_id}</span>
                  </div>
                </div>
                {prediction.predictions.map((value, index) => (
                  <div className="prediction-output" key={`${index}-${value}`}>
                    <span>Record {index + 1}</span>
                    <strong>{value}</strong>
                  </div>
                ))}
              </div>
            ) : (
              <EmptyState
                description="Submit valid feature records to see the model's output."
                icon={Beaker}
                title="Waiting for input"
              />
            )}
          </Panel>
        </div>
      )}
    </div>
  )
}
