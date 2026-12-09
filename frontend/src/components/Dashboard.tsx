import {
  Activity,
  ArrowUpRight,
  BrainCircuit,
  Database,
  Layers3,
  Plus,
} from 'lucide-react'
import { motion } from 'framer-motion'
import type { DatasetSummary, ModelVersion, PageId } from '../types'
import { latestModels } from '../modelUtils'
import { formatPercent } from '../formatters'
import { TrainingMetricsCharts } from './MetricsCharts'
import {
  ActionButton,
  EmptyState,
  MetricCard,
  PageHeader,
  Panel,
  StatusChip,
} from './ui'

interface DashboardProps {
  models: ModelVersion[]
  dataset: DatasetSummary | null
  registryLoading: boolean
  onNavigate: (page: PageId) => void
}

function average(values: number[]): number | undefined {
  return values.length
    ? values.reduce((total, value) => total + value, 0) / values.length
    : undefined
}

export function Dashboard({
  models,
  dataset,
  registryLoading,
  onNavigate,
}: DashboardProps) {
  const latest = latestModels(models)
  const accuracy = average(latest.map((model) => model.metrics.accuracy))
  const f1 = average(latest.map((model) => model.metrics.f1_score))
  const loss = average(latest.map((model) => model.metrics.loss))
  const mostRecent = latest[0]

  return (
    <div className="page-stack">
      <PageHeader
        description="A clear view of your local models, experiments, and training quality."
        eyebrow="WORKSPACE OVERVIEW"
        title="Engineering dashboard"
        action={
          <ActionButton
            icon={Plus}
            onClick={() => onNavigate('training-studio')}
          >
            New training run
          </ActionButton>
        }
      />

      <motion.section
        animate={{ opacity: 1, y: 0 }}
        className="welcome-banner"
        initial={{ opacity: 0, y: 8 }}
        transition={{ duration: 0.35 }}
      >
        <div className="welcome-glow" />
        <div className="welcome-copy">
          <span className="welcome-kicker">
            <span className="live-indicator" />
            LOCAL AI WORKSPACE
          </span>
          <h3>Build. Train. Evaluate.</h3>
          <p>
            Your models and datasets stay in your own environment. Start with a
            dataset or continue an experiment.
          </p>
          <div className="welcome-actions">
            <ActionButton
              icon={Database}
              onClick={() => onNavigate('datasets')}
              variant="secondary"
            >
              Open datasets
            </ActionButton>
            <button
              className="text-button"
              onClick={() => onNavigate('model-studio')}
              type="button"
            >
              Explore models <ArrowUpRight size={15} />
            </button>
          </div>
        </div>
        <div aria-hidden="true" className="welcome-mark">
          <BrainCircuit size={92} strokeWidth={0.9} />
          <span />
          <i />
        </div>
      </motion.section>

      <section aria-label="Workspace metrics" className="metric-grid">
        <MetricCard
          accent="purple"
          detail={registryLoading ? 'Syncing registry…' : 'Saved model versions'}
          icon={BrainCircuit}
          label="Model versions"
          value={registryLoading ? '—' : String(models.length)}
        />
        <MetricCard
          accent="lime"
          detail={mostRecent ? `Latest: ${mostRecent.name}` : 'No completed runs'}
          icon={Activity}
          label="Mean accuracy"
          value={formatPercent(accuracy)}
        />
        <MetricCard
          accent="blue"
          detail={dataset ? dataset.name : 'No active dataset'}
          icon={Database}
          label="Active dataset"
          value={dataset ? dataset.rows.toLocaleString() : '—'}
        />
        <MetricCard
          accent="orange"
          detail="Across latest version per model"
          icon={Layers3}
          label="Mean loss"
          value={loss === undefined ? '—' : loss.toFixed(4)}
        />
      </section>

      {registryLoading && models.length === 0 ? (
        <div aria-label="Loading training metrics" className="loading-panel">
          <span className="spinner" />
          <span>Loading metrics from the model registry…</span>
        </div>
      ) : (
        <TrainingMetricsCharts models={models} />
      )}

      <div className="dashboard-lower-grid">
        <Panel
          description="Latest saved model from each model family"
          title="Recent models"
          action={
            <button
              className="panel-link"
              onClick={() => onNavigate('registry')}
              type="button"
            >
              View registry <ArrowUpRight size={14} />
            </button>
          }
        >
          {latest.length === 0 ? (
            <EmptyState
              actionLabel="Train your first model"
              description="Trained models will appear here with their measured scores."
              icon={BrainCircuit}
              onAction={() => onNavigate('training-studio')}
              title="No models registered yet"
            />
          ) : (
            <div className="recent-model-list">
              {latest.slice(0, 4).map((model) => (
                <button
                  className="recent-model-row"
                  key={model.id}
                  onClick={() => onNavigate('model-studio')}
                  type="button"
                >
                  <span className="model-type-icon">
                    <BrainCircuit size={17} />
                  </span>
                  <span className="recent-model-name">
                    <strong>{model.name}</strong>
                    <small>
                      v{model.version} ·{' '}
                      {model.algorithm === 'neural_network'
                        ? 'Neural network'
                        : 'Random Forest'}
                    </small>
                  </span>
                  <span className="recent-model-score">
                    <strong>{formatPercent(model.metrics.accuracy)}</strong>
                    <small>accuracy</small>
                  </span>
                  <ArrowUpRight className="row-arrow" size={15} />
                </button>
              ))}
            </div>
          )}
        </Panel>

        <Panel
          description="Mean score across the latest version of each model"
          title="Evaluation snapshot"
        >
          {latest.length === 0 ? (
            <EmptyState
              description="Train a model to populate this evaluation summary."
              icon={Activity}
              title="Scores will appear here"
            />
          ) : (
            <div className="evaluation-list">
              <EvaluationRow label="Accuracy" value={accuracy} tone="purple" />
              <EvaluationRow
                label="Precision"
                value={average(latest.map((model) => model.metrics.precision))}
                tone="lime"
              />
              <EvaluationRow
                label="Recall"
                value={average(latest.map((model) => model.metrics.recall))}
                tone="blue"
              />
              <EvaluationRow label="F1 score" value={f1} tone="orange" />
              <div className="evaluation-footnote">
                <StatusChip tone="success">Holdout evaluation</StatusChip>
                <span>Metrics returned by the local API</span>
              </div>
            </div>
          )}
        </Panel>
      </div>
    </div>
  )
}

function EvaluationRow({
  label,
  value,
  tone,
}: {
  label: string
  value: number | undefined
  tone: 'purple' | 'lime' | 'blue' | 'orange'
}) {
  const width = value === undefined ? 0 : Math.max(0, Math.min(1, value)) * 100
  return (
    <div className={`evaluation-row tone-${tone}`}>
      <div>
        <span>{label}</span>
        <strong>{formatPercent(value)}</strong>
      </div>
      <div className="progress-track">
        <span style={{ width: `${width}%` }} />
      </div>
    </div>
  )
}
