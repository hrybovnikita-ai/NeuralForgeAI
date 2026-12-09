import { useMemo, useState } from 'react'
import { ArrowUpRight, BrainCircuit, Plus, Sparkles } from 'lucide-react'
import type { ModelVersion, PageId } from '../types'
import { algorithmLabel, latestModels } from '../modelUtils'
import { formatLoss, formatPercent } from '../formatters'
import {
  ActionButton,
  EmptyState,
  MetricCard,
  PageHeader,
  Panel,
  StatusChip,
} from './ui'

interface ModelStudioProps {
  models: ModelVersion[]
  initialModelId: string
  onNavigate: (page: PageId) => void
}

export function ModelStudio({
  models,
  initialModelId,
  onNavigate,
}: ModelStudioProps) {
  const latest = useMemo(() => latestModels(models), [models])
  const [selectedId, setSelectedId] = useState('')
  const selected =
    models.find((model) => model.id === (selectedId || initialModelId)) ??
    latest[0] ??
    null

  return (
    <div className="page-stack">
      <PageHeader
        description="Inspect trained model families, evaluation scores, and feature signatures."
        eyebrow="MODEL DEVELOPMENT"
        title="AI Model Studio"
        action={
          <ActionButton
            icon={Plus}
            onClick={() => onNavigate('training-studio')}
          >
            Train a model
          </ActionButton>
        }
      />
      {latest.length === 0 ? (
        <Panel title="Model studio">
          <EmptyState
            actionLabel="Open training studio"
            description="Models trained with this backend will be listed here. No sample models are shown."
            icon={BrainCircuit}
            onAction={() => onNavigate('training-studio')}
            title="Your model workspace is ready"
          />
        </Panel>
      ) : (
        <>
          <div className="studio-model-grid">
            {latest.map((model) => (
              <button
                aria-pressed={selected?.name === model.name}
                className={`studio-model-card${selected?.name === model.name ? ' is-selected' : ''}`}
                key={model.id}
                onClick={() => setSelectedId(model.id)}
                type="button"
              >
                <span className="studio-model-icon">
                  {model.algorithm === 'neural_network' ? (
                    <BrainCircuit size={19} />
                  ) : (
                    <Sparkles size={19} />
                  )}
                </span>
                <span className="studio-model-card-copy">
                  <strong>{model.name}</strong>
                  <small>{algorithmLabel(model.algorithm)}</small>
                </span>
                <StatusChip tone="purple">v{model.version}</StatusChip>
              </button>
            ))}
          </div>
          {selected && (
            <ModelDetails
              model={selected}
              models={models}
              onOpenRegistry={() => onNavigate('registry')}
            />
          )}
        </>
      )}
    </div>
  )
}

function ModelDetails({
  model,
  models,
  onOpenRegistry,
}: {
  model: ModelVersion
  models: ModelVersion[]
  onOpenRegistry: () => void
}) {
  const versions = models.filter((item) => item.name === model.name)
  return (
    <>
      <div className="model-detail-heading">
        <div>
          <span className="eyebrow">MODEL PROFILE</span>
          <h3>{model.name}</h3>
          <p>
            {algorithmLabel(model.algorithm)} · {model.id} ·{' '}
            {new Date(model.created_at).toLocaleString()}
          </p>
        </div>
        <ActionButton
          icon={ArrowUpRight}
          onClick={onOpenRegistry}
          variant="secondary"
        >
          View all versions
        </ActionButton>
      </div>
      <section aria-label="Model evaluation metrics" className="metric-grid">
        <MetricCard
          accent="purple"
          detail="Holdout score"
          icon={Sparkles}
          label="Accuracy"
          value={formatPercent(model.metrics.accuracy)}
        />
        <MetricCard
          accent="lime"
          detail="Weighted average"
          icon={Sparkles}
          label="Precision"
          value={formatPercent(model.metrics.precision)}
        />
        <MetricCard
          accent="blue"
          detail="Weighted average"
          icon={Sparkles}
          label="Recall"
          value={formatPercent(model.metrics.recall)}
        />
        <MetricCard
          accent="orange"
          detail={`${versions.length} saved version${versions.length === 1 ? '' : 's'}`}
          icon={Sparkles}
          label="Loss / F1"
          value={`${formatLoss(model.metrics.loss)} / ${formatPercent(model.metrics.f1_score)}`}
        />
      </section>
      <div className="two-column-layout">
        <Panel
          description="Feature names expected by the prediction endpoint"
          title={`Input features · ${model.features.length}`}
        >
          <div className="token-list">
            {model.features.map((feature) => (
              <span className="code-token" key={feature}>
                {feature}
              </span>
            ))}
          </div>
        </Panel>
        <Panel
          description="Labels emitted by the trained classifier"
          title={`Target classes · ${model.classes.length}`}
        >
          <div className="token-list">
            {model.classes.map((targetClass) => (
              <span className="code-token token-lime" key={targetClass}>
                {targetClass}
              </span>
            ))}
          </div>
        </Panel>
      </div>
    </>
  )
}
