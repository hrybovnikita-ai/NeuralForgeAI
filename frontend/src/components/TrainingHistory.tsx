import { useMemo } from 'react'
import { Clock3, Download } from 'lucide-react'
import type { ModelVersion } from '../types'
import { newestFirst, algorithmLabel } from '../modelUtils'
import { TrainingMetricsCharts } from './MetricsCharts'
import { formatLoss, formatPercent } from '../formatters'
import {
  ActionButton,
  EmptyState,
  PageHeader,
  Panel,
  StatusChip,
} from './ui'

export function TrainingHistory({
  models,
  loading,
}: {
  models: ModelVersion[]
  loading: boolean
}) {
  const sorted = useMemo(() => newestFirst(models), [models])
  const exportHistory = () => {
    const header = [
      'model',
      'version',
      'algorithm',
      'created_at',
      'accuracy',
      'loss',
      'precision',
      'recall',
      'f1_score',
    ]
    const rows = sorted.map((model) =>
      [
        model.name,
        model.version,
        model.algorithm,
        model.created_at,
        model.metrics.accuracy,
        model.metrics.loss,
        model.metrics.precision,
        model.metrics.recall,
        model.metrics.f1_score,
      ]
        .map(csvCell)
        .join(','),
    )
    const url = URL.createObjectURL(
      new Blob([[header.join(','), ...rows].join('\n')], {
        type: 'text/csv;charset=utf-8',
      }),
    )
    const link = document.createElement('a')
    link.href = url
    link.download = 'neuralforge-training-history.csv'
    link.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="page-stack">
      <PageHeader
        description="Evaluation history is assembled from model versions saved by the backend."
        eyebrow="EXPERIMENTS"
        title="Training history"
        action={
          <ActionButton
            disabled={sorted.length === 0}
            icon={Download}
            onClick={exportHistory}
            variant="secondary"
          >
            Export CSV
          </ActionButton>
        }
      />
      {loading && models.length === 0 ? (
        <div className="loading-panel">
          <span className="spinner" />
          <span>Loading saved training versions…</span>
        </div>
      ) : (
        <>
          <TrainingMetricsCharts models={models} />
          <Panel
            description={`${models.length} saved evaluation${models.length === 1 ? '' : 's'}`}
            title="Run history"
          >
            {sorted.length === 0 ? (
              <EmptyState
                description="Completed training runs will be listed here from the live model registry."
                icon={Clock3}
                title="No training history yet"
              />
            ) : (
              <div className="table-scroll">
                <table className="data-table history-table">
                  <thead>
                    <tr>
                      <th>Model version</th>
                      <th>Algorithm</th>
                      <th>Accuracy</th>
                      <th>Loss</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>F1 score</th>
                      <th>Completed</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sorted.map((model) => (
                      <tr key={model.id}>
                        <td>
                          <strong>{model.name}</strong>
                          <small className="table-subline">v{model.version}</small>
                        </td>
                        <td>{algorithmLabel(model.algorithm)}</td>
                        <td className="metric-cell">
                          {formatPercent(model.metrics.accuracy)}
                        </td>
                        <td className="metric-cell">
                          {formatLoss(model.metrics.loss)}
                        </td>
                        <td className="metric-cell">
                          {formatPercent(model.metrics.precision)}
                        </td>
                        <td className="metric-cell">
                          {formatPercent(model.metrics.recall)}
                        </td>
                        <td>
                          <StatusChip tone="success">
                            {formatPercent(model.metrics.f1_score)}
                          </StatusChip>
                        </td>
                        <td className="date-cell">
                          {new Date(model.created_at).toLocaleString()}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Panel>
        </>
      )}
    </div>
  )
}

function csvCell(value: string | number): string {
  const text = String(value)
  return `"${text.replaceAll('"', '""')}"`
}
