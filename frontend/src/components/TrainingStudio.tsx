import { useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import {
  AlertCircle,
  BrainCircuit,
  CircleHelp,
  LoaderCircle,
  Play,
} from 'lucide-react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type {
  Algorithm,
  DatasetSummary,
  LossFunction,
  ModelVersion,
  TrainingJob,
  TrainingRequest,
} from '../types'
import { NeuralForgeApi } from '../api'
import { formatLoss, formatPercent } from '../formatters'
import {
  ActionButton,
  EmptyState,
  PageHeader,
  Panel,
  StatusChip,
} from './ui'
import { LlmTrainingPanel } from './LlmTrainingPanel'

interface TrainingStudioProps {
  api: NeuralForgeApi
  dataset: DatasetSummary | null
  onNavigateToDatasets: () => void
  onTrained: (model: ModelVersion) => void
}

export function TrainingStudio({
  api,
  dataset,
  onNavigateToDatasets,
  onTrained,
}: TrainingStudioProps) {
  const [modelName, setModelName] = useState('')
  const [algorithm, setAlgorithm] = useState<Algorithm>('random_forest')
  const [testSize, setTestSize] = useState('0.2')
  const [randomState, setRandomState] = useState('42')
  const [nEstimators, setNEstimators] = useState('100')
  const [maxDepth, setMaxDepth] = useState('')
  const [epochs, setEpochs] = useState('100')
  const [batchSize, setBatchSize] = useState('64')
  const [learningRate, setLearningRate] = useState('0.001')
  const [hiddenUnits, setHiddenUnits] = useState('64')
  const [sequenceLength, setSequenceLength] = useState('8')
  const [contamination, setContamination] = useState('0.05')
  const [anomalyClass, setAnomalyClass] = useState('')
  const [device, setDevice] = useState<'auto' | 'cpu' | 'cuda'>('auto')
  const [earlyStoppingPatience, setEarlyStoppingPatience] = useState('10')
  const [tune, setTune] = useState(false)
  const [tuningTrials, setTuningTrials] = useState('10')
  const [lossFunction, setLossFunction] =
    useState<LossFunction>('cross_entropy')
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState('')
  const [job, setJob] = useState<TrainingJob | null>(null)
  const training = starting || job?.status === 'queued' || job?.status === 'running'
  const isAnomalyModel =
    algorithm === 'isolation_forest' || algorithm === 'autoencoder'
  const supportsCuda =
    algorithm === 'xgboost' ||
    algorithm === 'pytorch_mlp' ||
    algorithm === 'neural_network' ||
    algorithm === 'lstm' ||
    algorithm === 'autoencoder'
  const result = job?.result ?? null

  useEffect(() => {
    const jobId = job?.id
    const jobStatus = job?.status
    if (!jobId || !jobStatus || !['queued', 'running'].includes(jobStatus)) return
    let active = true
    let timer: number | undefined

    const poll = async () => {
      try {
        const updated = await api.trainingJob(jobId)
        if (!active) return
        setJob(updated)
        if (updated.status === 'completed' && updated.result) {
          onTrained(updated.result)
        } else if (['queued', 'running'].includes(updated.status)) {
          timer = window.setTimeout(() => void poll(), 800)
        }
      } catch (pollError) {
        if (!active) return
        setError(
          pollError instanceof Error
            ? `Progress polling failed: ${pollError.message}`
            : 'Could not retrieve training progress.',
        )
        timer = window.setTimeout(() => void poll(), 1500)
      }
    }

    timer = window.setTimeout(() => void poll(), 250)
    return () => {
      active = false
      if (timer !== undefined) window.clearTimeout(timer)
    }
  }, [api, job?.id, job?.status, onTrained])

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    if (!dataset) return
    setStarting(true)
    setError('')
    setJob(null)
    const payload: TrainingRequest = {
      model_name: modelName.trim(),
      target: dataset.target,
      records: dataset.records,
      algorithm,
      test_size: Number(testSize),
      random_state: Number(randomState),
      n_estimators: Number(nEstimators),
      max_depth: maxDepth ? Number(maxDepth) : null,
      epochs: Number(epochs),
      batch_size: Number(batchSize),
      learning_rate: Number(learningRate),
      hidden_units: Number(hiddenUnits),
      loss_function: lossFunction,
      device,
      early_stopping_patience: Number(earlyStoppingPatience),
      sequence_length: Number(sequenceLength),
      contamination: Number(contamination),
      ...(isAnomalyModel ? { anomaly_class: anomalyClass } : {}),
      tune,
      tuning_trials: Number(tuningTrials),
    }
    try {
      setJob(await api.startTraining(payload))
    } catch (trainingError) {
      setError(
        trainingError instanceof Error
          ? trainingError.message
          : 'Training failed.',
      )
    } finally {
      setStarting(false)
    }
  }

  if (!dataset) {
    return (
      <div className="page-stack">
        <PageHeader
          description="Monitor local LLM pretrain/SFT and configure tabular model experiments."
          eyebrow="EXPERIMENTS"
          title="Model training studio"
        />
        <LlmTrainingPanel api={api} />
        <Panel title="Dataset required">
          <EmptyState
            actionLabel="Open dataset manager"
            description="Import a CSV and validate it with the backend before starting tabular training."
            icon={BrainCircuit}
            onAction={onNavigateToDatasets}
            title="No active dataset for tabular training"
          />
        </Panel>
      </div>
    )
  }

  return (
    <div className="page-stack">
      <PageHeader
        description="Live local LLM telemetry plus tabular estimator configuration."
        eyebrow="EXPERIMENTS"
        title="Model training studio"
        action={
          <StatusChip tone="success">
            {dataset.name} · {dataset.rows.toLocaleString()} rows
          </StatusChip>
        }
      />
      <LlmTrainingPanel api={api} />
      <form className="training-layout" onSubmit={(event) => void submit(event)}>
        <Panel
          className="training-config-panel"
          description="All parameters are validated again by FastAPI before training."
          title="Training configuration"
        >
          <div className="form-grid">
            <label className="form-field span-two" htmlFor="model-name">
              <span>Model name</span>
              <input
                autoComplete="off"
                id="model-name"
                maxLength={48}
                onChange={(event) => setModelName(event.currentTarget.value)}
                pattern="[A-Za-z0-9][A-Za-z0-9_-]{0,47}"
                placeholder="e.g. customer-churn"
                required
                title="Use 1–48 letters, numbers, underscores, or hyphens."
                value={modelName}
              />
              <small>Creates a new version when this name already exists.</small>
            </label>
            <label className="form-field" htmlFor="algorithm">
              <span>Algorithm</span>
              <select
                id="algorithm"
                onChange={(event) =>
                  setAlgorithm(event.currentTarget.value as Algorithm)
                }
                value={algorithm}
              >
                <option value="random_forest">Random Forest</option>
                <option value="isolation_forest">Isolation Forest</option>
                <option value="xgboost">XGBoost</option>
                <option value="pytorch_mlp">PyTorch MLP</option>
                <option value="lstm">LSTM sequence classifier</option>
                <option value="autoencoder">PyTorch autoencoder</option>
              </select>
            </label>
            <label className="form-field" htmlFor="target-column-display">
              <span>Prediction target</span>
              <input
                id="target-column-display"
                readOnly
                value={dataset.target}
              />
            </label>
            <label className="form-field" htmlFor="test-size">
              <span>Test split</span>
              <select
                id="test-size"
                onChange={(event) => setTestSize(event.currentTarget.value)}
                value={testSize}
              >
                <option value="0.1">10% holdout</option>
                <option value="0.2">20% holdout</option>
                <option value="0.25">25% holdout</option>
                <option value="0.3">30% holdout</option>
              </select>
            </label>
            <label className="form-field" htmlFor="random-state">
              <span>Random seed</span>
              <input
                id="random-state"
                max="2147483647"
                min="0"
                onChange={(event) => setRandomState(event.currentTarget.value)}
                type="number"
                value={randomState}
              />
            </label>
          </div>

          <div className="form-divider">
            <span>MODEL PARAMETERS</span>
            <span className="divider-line" />
          </div>

          {['random_forest', 'xgboost', 'isolation_forest'].includes(algorithm) && (
            <div className="form-grid">
              <label className="form-field" htmlFor="n-estimators">
                <span>
                  {algorithm === 'xgboost'
                    ? 'Boosting rounds'
                    : algorithm === 'isolation_forest'
                      ? 'Isolation trees'
                      : 'Number of trees'}
                </span>
                <input
                  id="n-estimators"
                  max="1000"
                  min="1"
                  onChange={(event) => setNEstimators(event.currentTarget.value)}
                  type="number"
                  value={nEstimators}
                />
              </label>
              {algorithm !== 'isolation_forest' && (
                <label className="form-field" htmlFor="max-depth">
                  <span>Maximum depth</span>
                  <input
                    id="max-depth"
                    max="100"
                    min="1"
                    onChange={(event) => setMaxDepth(event.currentTarget.value)}
                    placeholder="No limit"
                    type="number"
                    value={maxDepth}
                  />
                </label>
              )}
              {algorithm === 'xgboost' && (
                <label className="form-field" htmlFor="learning-rate">
                  <span>Learning rate</span>
                  <input
                    id="learning-rate"
                    max="1"
                    min="0.000001"
                    onChange={(event) => setLearningRate(event.currentTarget.value)}
                    step="any"
                    type="number"
                    value={learningRate}
                  />
                </label>
              )}
            </div>
          )}
          {['pytorch_mlp', 'neural_network', 'lstm', 'autoencoder'].includes(
            algorithm,
          ) && (
            <div className="form-grid">
              <label className="form-field" htmlFor="epochs">
                <span>Epochs</span>
                <input
                  id="epochs"
                  max="1000"
                  min="1"
                  onChange={(event) => setEpochs(event.currentTarget.value)}
                  type="number"
                  value={epochs}
                />
              </label>
              <label className="form-field" htmlFor="learning-rate">
                <span>Learning rate</span>
                <input
                  id="learning-rate"
                  max="1"
                  min="0.000001"
                  onChange={(event) =>
                    setLearningRate(event.currentTarget.value)
                  }
                  step="any"
                  type="number"
                  value={learningRate}
                />
              </label>
              <label className="form-field" htmlFor="batch-size">
                <span>Batch size</span>
                <input
                  id="batch-size"
                  max="2048"
                  min="1"
                  onChange={(event) => setBatchSize(event.currentTarget.value)}
                  type="number"
                  value={batchSize}
                />
              </label>
              <label className="form-field" htmlFor="hidden-units">
                <span>Hidden units</span>
                <input
                  id="hidden-units"
                  max="512"
                  min="1"
                  onChange={(event) => setHiddenUnits(event.currentTarget.value)}
                  type="number"
                  value={hiddenUnits}
                />
              </label>
              {algorithm !== 'autoencoder' && algorithm !== 'lstm' && (
                <label className="form-field" htmlFor="loss-function">
                  <span>Loss function</span>
                  <select
                    id="loss-function"
                    onChange={(event) =>
                      setLossFunction(event.currentTarget.value as LossFunction)
                    }
                    value={lossFunction}
                  >
                    <option value="cross_entropy">Cross entropy</option>
                    <option
                      disabled={dataset.classes.length !== 2}
                      value="bce_with_logits"
                    >
                      Binary cross entropy
                      {dataset.classes.length !== 2 ? ' (binary only)' : ''}
                    </option>
                  </select>
                </label>
              )}
              {algorithm === 'lstm' && (
                <label className="form-field" htmlFor="sequence-length">
                  <span>Sequence length</span>
                  <input
                    id="sequence-length"
                    max="256"
                    min="2"
                    onChange={(event) => setSequenceLength(event.currentTarget.value)}
                    type="number"
                    value={sequenceLength}
                  />
                </label>
              )}
            </div>
          )}

          {isAnomalyModel && (
            <div className="form-grid">
              <label className="form-field" htmlFor="anomaly-class">
                <span>Anomaly class</span>
                <select
                  id="anomaly-class"
                  onChange={(event) => setAnomalyClass(event.currentTarget.value)}
                  required
                  value={anomalyClass}
                >
                  <option value="">Select the anomalous target class</option>
                  {dataset.classes.map((className) => (
                    <option key={className} value={className}>
                      {className}
                    </option>
                  ))}
                </select>
              </label>
              <label className="form-field" htmlFor="contamination">
                <span>Expected anomaly fraction</span>
                <input
                  id="contamination"
                  max="0.49"
                  min="0.001"
                  onChange={(event) => setContamination(event.currentTarget.value)}
                  step="any"
                  type="number"
                  value={contamination}
                />
              </label>
            </div>
          )}

          <div className="form-grid">
            <label className="form-field" htmlFor="compute-device">
              <span>Compute device</span>
              <select
                id="compute-device"
                onChange={(event) =>
                  setDevice(event.currentTarget.value as 'auto' | 'cpu' | 'cuda')
                }
                value={device}
              >
                <option value="auto">Automatic</option>
                <option value="cpu">CPU</option>
                <option disabled={!supportsCuda} value="cuda">
                  CUDA (when available)
                </option>
              </select>
            </label>
            {supportsCuda && (
              <label className="form-field" htmlFor="early-stopping-patience">
                <span>Early stopping patience</span>
                <input
                  id="early-stopping-patience"
                  max="100"
                  min="0"
                  onChange={(event) =>
                    setEarlyStoppingPatience(event.currentTarget.value)
                  }
                  title="Set to 0 to disable early stopping where supported."
                  type="number"
                  value={earlyStoppingPatience}
                />
              </label>
            )}
          </div>

          <div className="form-grid">
            <label className="form-field span-two" htmlFor="optuna-tune">
              <span>Hyperparameter tuning</span>
              <div className="checkbox-field">
                <input
                  checked={tune}
                  id="optuna-tune"
                  onChange={(event) => setTune(event.currentTarget.checked)}
                  type="checkbox"
                />
                <span>Search with local Optuna studies</span>
              </div>
            </label>
            {tune && (
              <label className="form-field" htmlFor="tuning-trials">
                <span>Optuna trials</span>
                <input
                  id="tuning-trials"
                  max="50"
                  min="1"
                  onChange={(event) => setTuningTrials(event.currentTarget.value)}
                  type="number"
                  value={tuningTrials}
                />
              </label>
            )}
          </div>

          <div className="training-submit-row">
            <div className="inline-hint">
              <CircleHelp size={15} />
              <span>
                {isAnomalyModel
                  ? 'Anomaly models learn from normal rows and are scored against the selected target class.'
                  : 'Training runs locally; evaluation metrics use the holdout split.'}
              </span>
            </div>
            <ActionButton
              disabled={training || !modelName.trim()}
              icon={training ? LoaderCircle : Play}
            >
              {training ? 'Training locally…' : 'Start training'}
            </ActionButton>
          </div>
          {error && <InlineError message={error} />}
        </Panel>

        {training && job && (
          <Panel
            description={job.message}
            title={`Training progress · ${job.stage}`}
          >
            <div
              aria-label="Training progress"
              aria-valuemax={100}
              aria-valuemin={0}
              aria-valuenow={job.progress}
              className="training-progress-track"
              role="progressbar"
            >
              <span style={{ width: `${job.progress}%` }} />
            </div>
            <div className="training-progress-meta">
              <span>{job.progress}%</span>
              <span>
                {job.checkpoint_available
                  ? 'Checkpoint saved'
                  : 'Checkpoint pending'}
              </span>
            </div>
            {job.metrics && (
              <div className="result-metrics">
                {job.metrics.accuracy !== undefined && (
                  <ResultMetric
                    label="Accuracy"
                    value={formatPercent(job.metrics.accuracy)}
                  />
                )}
                {job.metrics.loss !== undefined && (
                  <ResultMetric
                    label="Loss"
                    value={formatLoss(job.metrics.loss)}
                  />
                )}
                {job.metrics.precision !== undefined && (
                  <ResultMetric
                    label="Precision"
                    value={formatPercent(job.metrics.precision)}
                  />
                )}
                {job.metrics.recall !== undefined && (
                  <ResultMetric
                    label="Recall"
                    value={formatPercent(job.metrics.recall)}
                  />
                )}
                {job.metrics.f1_score !== undefined && (
                  <ResultMetric
                    label="F1 score"
                    value={formatPercent(job.metrics.f1_score)}
                  />
                )}
              </div>
            )}
            {job.history.length > 1 && (
              <div className="training-live-chart">
                <ResponsiveContainer height={190} width="100%">
                  <LineChart data={job.history}>
                    <CartesianGrid stroke="rgba(255,255,255,0.07)" />
                    <XAxis dataKey="step" stroke="#77747f" />
                    <YAxis domain={[0, 1]} stroke="#77747f" />
                    <Tooltip />
                    <Line
                      dataKey="accuracy"
                      dot={false}
                      name="Accuracy"
                      stroke="#a3e635"
                      strokeWidth={2}
                      type="monotone"
                    />
                    <Line
                      dataKey="f1_score"
                      dot={false}
                      name="F1"
                      stroke="#a855f7"
                      strokeWidth={2}
                      type="monotone"
                    />
                    <Line
                      dataKey="loss"
                      dot={false}
                      name="Loss"
                      stroke="#60a5fa"
                      strokeWidth={1.5}
                      type="monotone"
                      yAxisId="loss"
                    />
                    <YAxis
                      hide
                      id="loss"
                      orientation="right"
                      yAxisId="loss"
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            )}
          </Panel>
        )}

        {job?.status === 'failed' && (
          <Panel title="Training failed">
            <InlineError message={job.error ?? 'Training failed.'} />
          </Panel>
        )}

        <div className="training-side">
          <Panel
            description="Dataset passed to the backend for this run"
            title="Run context"
          >
            <div className="context-list">
              <ContextItem label="Dataset" value={dataset.name} />
              <ContextItem label="Rows" value={dataset.rows.toLocaleString()} />
              <ContextItem label="Feature columns" value={String(dataset.features.length)} />
              <ContextItem label="Target" value={dataset.target} />
              <ContextItem label="Classes" value={dataset.classes.join(', ')} />
            </div>
            <div className="local-only-note">
              <span className="live-indicator" />
              Data is sent only to the configured NeuralForge API.
            </div>
          </Panel>

          {result ? (
            <Panel
              description={`${result.id} · ${new Date(result.created_at).toLocaleString()}`}
              title="Training complete"
            >
              <div className="result-metrics">
                <ResultMetric
                  label="Accuracy"
                  value={formatPercent(result.metrics.accuracy)}
                />
                <ResultMetric label="Loss" value={formatLoss(result.metrics.loss)} />
                <ResultMetric
                  label="Precision"
                  value={formatPercent(result.metrics.precision)}
                />
                <ResultMetric
                  label="Recall"
                  value={formatPercent(result.metrics.recall)}
                />
                <ResultMetric
                  label="F1 score"
                  value={formatPercent(result.metrics.f1_score)}
                />
              </div>
            </Panel>
          ) : (
            <Panel title="Evaluation metrics">
              <div className="pending-metrics">
                <span>Accuracy</span>
                <span>Loss</span>
                <span>Precision</span>
                <span>Recall</span>
                <span>F1 score</span>
                <p>Real scores appear here when the API completes training.</p>
              </div>
            </Panel>
          )}
        </div>
      </form>
    </div>
  )
}

function ContextItem({ label, value }: { label: string; value: string }) {
  return (
    <div className="context-item">
      <span>{label}</span>
      <strong title={value}>{value}</strong>
    </div>
  )
}

function ResultMetric({ label, value }: { label: string; value: string }) {
  return (
    <div className="result-metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  )
}

function InlineError({ message }: { message: string }) {
  return (
    <div className="error-message" role="alert">
      <AlertCircle size={16} />
      <span>{message}</span>
    </div>
  )
}
