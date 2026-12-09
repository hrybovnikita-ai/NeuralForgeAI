import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { ChartNoAxesCombined } from 'lucide-react'
import type { ModelVersion } from '../types'
import { EmptyState, Panel } from './ui'

const metricLines = [
  { key: 'accuracy', label: 'Accuracy', color: '#a855f7' },
  { key: 'precision', label: 'Precision', color: '#a3e635' },
  { key: 'recall', label: 'Recall', color: '#5eead4' },
  { key: 'f1_score', label: 'F1 score', color: '#60a5fa' },
] as const

function historyData(models: ModelVersion[]) {
  return [...models]
    .sort(
      (left, right) =>
        new Date(left.created_at).getTime() - new Date(right.created_at).getTime(),
    )
    .map((model) => ({
      ...model.metrics,
      label: `${model.name} v${model.version}`,
    }))
    .slice(-20)
}

function ChartEmpty() {
  return (
    <div className="chart-empty">
      <EmptyState
        description="Metrics will appear here after the first model is trained."
        icon={ChartNoAxesCombined}
        title="No training metrics yet"
      />
    </div>
  )
}

export function TrainingMetricsCharts({
  models,
  compact = false,
}: {
  models: ModelVersion[]
  compact?: boolean
}) {
  const data = historyData(models)

  return (
    <div className={`chart-grid${compact ? ' chart-grid-compact' : ''}`}>
      <Panel
        className="chart-panel"
        description="Evaluation scores from saved model versions"
        title="Model quality"
      >
        {data.length === 0 ? (
          <ChartEmpty />
        ) : (
          <div className="chart-wrap">
            <ResponsiveContainer height="100%" minHeight={250} width="100%">
              <LineChart data={data} margin={{ top: 10, right: 12, bottom: 4, left: -18 }}>
                <CartesianGrid
                  stroke="rgba(255,255,255,.07)"
                  strokeDasharray="3 5"
                  vertical={false}
                />
                <XAxis
                  axisLine={false}
                  dataKey="label"
                  tick={{ fill: '#85838d', fontSize: 10 }}
                  tickLine={false}
                />
                <YAxis
                  axisLine={false}
                  domain={[0, 1]}
                  tick={{ fill: '#85838d', fontSize: 10 }}
                  tickFormatter={(value: number) => `${Math.round(value * 100)}%`}
                  tickLine={false}
                  width={44}
                />
                <Tooltip
                  contentStyle={{
                    background: '#17171b',
                    border: '1px solid rgba(255,255,255,.1)',
                    borderRadius: 12,
                    color: '#f5f4f7',
                    fontSize: 12,
                  }}
                  formatter={(value) =>
                    typeof value === 'number' ? `${(value * 100).toFixed(1)}%` : value
                  }
                />
                <Legend
                  iconType="circle"
                  wrapperStyle={{ fontSize: 11, paddingTop: 10 }}
                />
                {metricLines.map((metric) => (
                  <Line
                    activeDot={{ r: 4, strokeWidth: 0 }}
                    dataKey={metric.key}
                    dot={{ r: 2, strokeWidth: 0 }}
                    key={metric.key}
                    name={metric.label}
                    stroke={metric.color}
                    strokeWidth={2}
                    type="monotone"
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </Panel>

      <Panel
        className="chart-panel"
        description="Holdout loss for each saved version"
        title="Loss trend"
      >
        {data.length === 0 ? (
          <ChartEmpty />
        ) : (
          <div className="chart-wrap">
            <ResponsiveContainer height="100%" minHeight={250} width="100%">
              <LineChart data={data} margin={{ top: 10, right: 12, bottom: 4, left: -18 }}>
                <CartesianGrid
                  stroke="rgba(255,255,255,.07)"
                  strokeDasharray="3 5"
                  vertical={false}
                />
                <XAxis
                  axisLine={false}
                  dataKey="label"
                  tick={{ fill: '#85838d', fontSize: 10 }}
                  tickLine={false}
                />
                <YAxis
                  axisLine={false}
                  tick={{ fill: '#85838d', fontSize: 10 }}
                  tickLine={false}
                  width={44}
                />
                <Tooltip
                  contentStyle={{
                    background: '#17171b',
                    border: '1px solid rgba(255,255,255,.1)',
                    borderRadius: 12,
                    color: '#f5f4f7',
                    fontSize: 12,
                  }}
                  formatter={(value) =>
                    typeof value === 'number' ? value.toFixed(4) : value
                  }
                />
                <Line
                  activeDot={{ r: 4, strokeWidth: 0 }}
                  dataKey="loss"
                  dot={{ r: 3, strokeWidth: 0 }}
                  name="Loss"
                  stroke="#fb923c"
                  strokeWidth={2}
                  type="monotone"
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </Panel>
    </div>
  )
}
