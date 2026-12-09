import { useMemo, useState } from 'react'
import { ArrowUpRight, Boxes, BrainCircuit, Search } from 'lucide-react'
import type { ModelVersion, PageId } from '../types'
import { algorithmLabel, newestFirst } from '../modelUtils'
import { formatLoss, formatPercent } from '../formatters'
import {
  ActionButton,
  EmptyState,
  PageHeader,
  Panel,
  StatusChip,
} from './ui'

interface ModelRegistryProps {
  models: ModelVersion[]
  loading: boolean
  onNavigate: (page: PageId) => void
  onSelectModel: (model: ModelVersion) => void
}

export function ModelRegistry({
  models,
  loading,
  onNavigate,
  onSelectModel,
}: ModelRegistryProps) {
  const [query, setQuery] = useState('')
  const sorted = useMemo(() => newestFirst(models), [models])
  const filtered = sorted.filter((model) =>
    `${model.name} ${model.algorithm} ${model.id}`
      .toLowerCase()
      .includes(query.trim().toLowerCase()),
  )

  return (
    <div className="page-stack">
      <PageHeader
        description="Browse model versions and their measured evaluation metrics."
        eyebrow="MODEL OPERATIONS"
        title="Model registry"
        action={
          <ActionButton
            icon={BrainCircuit}
            onClick={() => onNavigate('training-studio')}
            variant="secondary"
          >
            Train a model
          </ActionButton>
        }
      />
      <Panel
        action={
          <label className="table-search">
            <Search aria-hidden="true" size={15} />
            <span className="sr-only">Filter model versions</span>
            <input
              onChange={(event) => setQuery(event.currentTarget.value)}
              placeholder="Filter registry"
              value={query}
            />
          </label>
        }
        description={`${models.length} version${models.length === 1 ? '' : 's'} returned by the backend`}
        title="Saved versions"
      >
        {loading && models.length === 0 ? (
          <div className="loading-panel">
            <span className="spinner" />
            <span>Loading registry from API…</span>
          </div>
        ) : filtered.length === 0 ? (
          <EmptyState
            actionLabel={query ? undefined : 'Open training studio'}
            description={
              query
                ? 'Try another model name or version.'
                : 'No saved versions are available from the backend yet.'
            }
            icon={Boxes}
            onAction={query ? undefined : () => onNavigate('training-studio')}
            title={query ? 'No matching versions' : 'Registry is empty'}
          />
        ) : (
          <div className="table-scroll">
            <table className="data-table registry-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Algorithm</th>
                  <th>Version</th>
                  <th>Accuracy</th>
                  <th>Loss</th>
                  <th>F1 score</th>
                  <th>Created</th>
                  <th aria-label="Actions" />
                </tr>
              </thead>
              <tbody>
                {filtered.map((model) => (
                  <tr key={model.id}>
                    <td>
                      <span className="table-model-name">
                        <span className="table-model-icon">
                          <BrainCircuit size={15} />
                        </span>
                        <strong>{model.name}</strong>
                      </span>
                    </td>
                    <td>{algorithmLabel(model.algorithm)}</td>
                    <td>
                      <StatusChip tone="purple">v{model.version}</StatusChip>
                    </td>
                    <td className="metric-cell">
                      {formatPercent(model.metrics.accuracy)}
                    </td>
                    <td className="metric-cell">
                      {formatLoss(model.metrics.loss)}
                    </td>
                    <td className="metric-cell">
                      {formatPercent(model.metrics.f1_score)}
                    </td>
                    <td className="date-cell">
                      {new Date(model.created_at).toLocaleString()}
                    </td>
                    <td>
                      <button
                        aria-label={`Open ${model.id}`}
                        className="icon-button table-action"
                        onClick={() => {
                          onSelectModel(model)
                          onNavigate('model-studio')
                        }}
                        type="button"
                      >
                        <ArrowUpRight size={15} />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </div>
  )
}
