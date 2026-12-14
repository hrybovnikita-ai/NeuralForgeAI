import type { LocalArtifact, NeuralForgeApi } from '../api'
import { useEffect, useMemo, useState } from 'react'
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
  api: NeuralForgeApi
  onOpen: (model: string) => void
  models: ModelVersion[]
  loading: boolean
  onNavigate: (page: PageId) => void
  onSelectModel: (model: ModelVersion) => void
}

export function ModelRegistry({
  api, onOpen,
  models,
  loading,
  onNavigate,
  onSelectModel,
}: ModelRegistryProps) {
  const [query, setQuery] = useState('')
  const [items, setItems] = useState<LocalArtifact[]>([])
  const [notice, setNotice] = useState('Scanning checkpoints...')
  const [revision, setRevision] = useState(0)
  const [family, setFamily] = useState('All')
  useEffect(() => {
    let active = true
    api.localArtifacts().then(rows => {
      if (active) {
        setItems(rows)
        setNotice(rows.length ? '' : 'No local checkpoints found.')
      }
    }).catch(() => { if (active) setNotice('Discovery failed. Retry the scan.') })
    return () => { active = false }
  }, [api, revision])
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
      <Panel title="Model Registry v2" description="Local files / structural checks only. Opening a studio does not start generation."
        action={<button className="forge-button" onClick={() => setRevision(v => v + 1)}>Rescan</button>}>
        <div className="forge-tools">
          {['All', 'LLM', 'LoRA', 'Vision'].map(name =>
            <button key={name} className="forge-button" aria-pressed={family === name}
              onClick={() => setFamily(name)}>{name}</button>)}
          <span>{items.length} files</span>
        </div>
        {notice && <p role="status">{notice}</p>}
        <div className="forge-list">
          {items.filter(row => family === 'All' || family === row.family).map(row =>
            <div key={row.path} className="forge-row">
              <b>{row.family}</b>
              <div><strong>{row.model ?? row.path}</strong>
                <small>{row.model && row.path + ' / '}{row.size_mb} MB</small></div>
              {row.model ? <button className="forge-button" onClick={() => onOpen(row.model!)}>
                {row.family === 'Vision' ? 'Open vision' : 'Open chat'}</button>
                : <span>{row.issue ?? 'Archive only'}</span>}
            </div>)}
        </div>
      </Panel>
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
