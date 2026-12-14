import { useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import {
  Activity,
  Cpu,
  Thermometer,
  MemoryStick,
  Zap,
  Clock,
  RefreshCw,
  ShieldCheck,
  Terminal,
  Target,
  TrendingDown,
} from 'lucide-react'

import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts'

import { NeuralForgeApi } from '../api'

import type {
  TrainingMonitorSummary,
  TrainingMetrics,
  TrainingHistoryPoint,
} from '../trainingMonitorTypes'

import './TrainingMonitorDashboard.css'

const api = new NeuralForgeApi()

const DEFAULT_MODEL = 'qwen25_1_5b_lora_v2'

const PURPLE = '#a855f7'
const LIME = '#a3e635'

function formatNumber(
  value: number | null | undefined,
  digits = 2,
): string {
  return typeof value === 'number' && Number.isFinite(value)
    ? value.toFixed(digits)
    : '—'
}

function formatPercent(
  value: number | null | undefined,
): string {
  return value == null ? '—' : `${formatNumber(value, 1)}%`
}

function formatAccuracy(
  value: number | null | undefined,
): string {
  return value == null ? '—' : formatPercent(value * 100)
}

function formatDate(
  value: string | null | undefined,
): string {
  if (!value) return '—'

  const date = new Date(value)

  return Number.isNaN(date.getTime())
    ? '—'
    : date.toLocaleString()
}

function formatDuration(
  seconds: number | null | undefined,
): string {
  if (seconds == null || !Number.isFinite(seconds)) return '—'

  const total = Math.max(0, Math.floor(seconds))

  const hours = Math.floor(total / 3600)
  const minutes = Math.floor((total % 3600) / 60)
  const secs = total % 60

  return [hours, minutes, secs]
    .map(value => String(value).padStart(2, '0'))
    .join(':')
}

function ProgressBar({
  value,
}: {
  value: number | null | undefined
}) {
  const progress = Math.max(0, Math.min(100, value ?? 0))

  return (
    <div
      className="tm-progress-track"
      role="progressbar"
      aria-label="Progress"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={value == null ? undefined : progress}
    >
      <motion.div
        className="tm-progress-fill"
        initial={false}
        animate={{ width: `${progress}%` }}
        transition={{ duration: 0.5 }}
      />
    </div>
  )
}

function MetricCard({
  label,
  value,
  icon: Icon,
  subtitle,
}: {
  label: string
  value: string
  icon: typeof Activity
  subtitle?: string
}) {
  return (
    <motion.article
      className="tm-metric-card"
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      whileHover={{ y: -3 }}
    >
      <div className="tm-metric-icon">
        <Icon size={22} />
      </div>

      <span className="tm-muted">{label}</span>

      <strong className="tm-metric-value">
        {value}
      </strong>

      {subtitle && (
        <small className="tm-muted">{subtitle}</small>
      )}
    </motion.article>
  )
}

type ChartSeries = {
  key: keyof TrainingHistoryPoint
  name: string
  color: string
}

function AnalyticsChart({
  title,
  data,
  series,
}: {
  title: string
  data: TrainingHistoryPoint[]
  series: ChartSeries[]
}) {
  const hasData = data.some(point =>
    series.some(item => point[item.key] != null),
  )

  return (
    <section className="tm-panel">
      <h3>{title}</h3>

      {!hasData ? (
        <div className="tm-empty">
          No checkpoint metrics available.
        </div>
      ) : (
        <div className="tm-chart">
          <ResponsiveContainer width="100%" height={280}>
            <LineChart data={data}>
              <CartesianGrid
                stroke="#303030"
                strokeDasharray="4 4"
                vertical={false}
              />

              <XAxis
                dataKey="step"
                type="number"
                domain={['dataMin', 'dataMax']}
                stroke="#888"
                tick={{ fontSize: 11 }}
              />

              <YAxis
                stroke="#888"
                tick={{ fontSize: 11 }}
                width={65}
              />

              <Tooltip
                contentStyle={{
                  background: '#171717',
                  border: '1px solid #333',
                  borderRadius: 15,
                  color: '#fff',
                }}
                labelStyle={{ color: '#aaa' }}
              />

              <Legend />

              {series.map(item => (
                <Line
                  key={item.key}
                  type="monotone"
                  dataKey={item.key}
                  name={item.name}
                  stroke={item.color}
                  strokeWidth={2}
                  dot={false}
                  connectNulls
                  isAnimationActive={false}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </section>
  )
}

export default function TrainingMonitorDashboard() {
  const [summary, setSummary] =
    useState<TrainingMonitorSummary | null>(null)

  const [models, setModels] =
    useState<TrainingMetrics[]>([])

  const [selectedModel, setSelectedModel] =
    useState(DEFAULT_MODEL)

  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [autoRefresh, setAutoRefresh] = useState(true)
  const [refreshInterval, setRefreshInterval] = useState(5000)
  const [refreshKey, setRefreshKey] = useState(0)
  const [error, setError] = useState<string | null>(null)

  // Sequential polling prevents overlapping refresh requests.
  useEffect(() => {
    let cancelled = false
    let timer: ReturnType<typeof setTimeout> | undefined

    async function refresh() {
      setRefreshing(true)

      try {
        const result = await api.trainingMonitorSummary(
          selectedModel,
        )

        if (cancelled) return

        setSummary(result)
        setError(null)

        // Model discovery is optional.
        try {
          const modelResult = await api.trainingMonitorModels()

          if (!cancelled && modelResult.status === 'online') {
            setModels(modelResult.models ?? [])
          }
        } catch {
          // Preserve the existing model list.
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : 'Training Monitor API is unavailable.',
          )
        }
      } finally {
        if (!cancelled) {
          setLoading(false)
          setRefreshing(false)

          if (autoRefresh) {
            timer = setTimeout(refresh, refreshInterval)
          }
        }
      }
    }

    void refresh()

    return () => {
      cancelled = true

      if (timer !== undefined) {
        clearTimeout(timer)
      }
    }
  }, [selectedModel, autoRefresh, refreshInterval, refreshKey])

  const currentSummary =
    summary?.selected_model === selectedModel
      ? summary
      : null

  const metrics = currentSummary?.model?.metrics
  const eta = currentSummary?.model?.eta
  const gpu = currentSummary?.gpu?.gpus?.[0]

  const processes =
    currentSummary?.processes?.processes ?? []

  const history = (metrics?.history ?? [])
    .filter(point => point.step != null)
    .sort((a, b) => (a.step ?? 0) - (b.step ?? 0))

  const accuracyHistory = history.map(point => ({
    ...point,
    token_accuracy:
      point.token_accuracy == null
        ? null
        : point.token_accuracy * 100,
    eval_token_accuracy:
      point.eval_token_accuracy == null
        ? null
        : point.eval_token_accuracy * 100,
  }))

  const modelNames = Array.from(
    new Set([
      selectedModel,
      DEFAULT_MODEL,
      ...models
        .map(model => model.model_name)
        .filter((name): name is string => Boolean(name)),
    ]),
  )

  const completionTime = eta?.estimated_completion_at

  const estimatedRemaining =
    completionTime && eta?.status === 'online'
      ? Math.max(
          0,
          (new Date(completionTime).getTime() - Date.now()) / 1000,
        )
      : null

  const status = error
    ? 'offline'
    : currentSummary?.status ?? 'unavailable'

  return (
    <div className="training-monitor-dashboard">

      {/* HEADER */}

      <header className="tm-header">
        <div className="tm-heading">
          <Activity size={30} color={PURPLE} />

          <div>
            <h1>Training Monitor</h1>

            <p className="tm-muted">
              AI Training & Hardware Analytics
            </p>
          </div>
        </div>

        <span className={`tm-status tm-status-${status}`}>
          {status}
        </span>
      </header>

      {/* CONTROLS */}

      <section className="tm-panel tm-controls">
        <label>
          <span>Training model</span>

          <select
            value={selectedModel}
            onChange={event => {
              setSelectedModel(event.target.value)
              setLoading(true)
            }}
          >
            {modelNames.map(name => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        </label>

        <label>
          <span>Refresh interval</span>

          <select
            value={refreshInterval}
            onChange={event =>
              setRefreshInterval(Number(event.target.value))
            }
          >
            <option value={5000}>5 seconds</option>
            <option value={10000}>10 seconds</option>
            <option value={30000}>30 seconds</option>
          </select>
        </label>

        <label className="tm-toggle">
          <input
            type="checkbox"
            checked={autoRefresh}
            onChange={event =>
              setAutoRefresh(event.target.checked)
            }
          />

          Auto Refresh
        </label>

        <button
          type="button"
          className="tm-button"
          disabled={refreshing}
          onClick={() => setRefreshKey(key => key + 1)}
        >
          <RefreshCw
            size={16}
            className={refreshing ? 'tm-spinning' : ''}
          />

          {refreshing ? 'Refreshing...' : 'Refresh'}
        </button>
      </section>

      {error && (
        <div className="tm-error" role="alert">
          {error}
          {summary && ' — Showing previously received data.'}
        </div>
      )}

      {loading && !currentSummary && (
        <div className="tm-panel tm-empty">
          Loading Training Monitor...
        </div>
      )}

      {currentSummary && (
        <>
          {/* GPU METRICS */}

          <div className="tm-metrics-grid">
            <MetricCard
              label="GPU Temperature"
              value={
                gpu?.temperature_c == null
                  ? '—'
                  : `${gpu.temperature_c}°C`
              }
              icon={Thermometer}
            />

            <MetricCard
              label="GPU Utilization"
              value={formatPercent(gpu?.gpu_utilization)}
              icon={Cpu}
            />

            <MetricCard
              label="VRAM Usage"
              value={formatPercent(gpu?.memory_percent)}
              icon={MemoryStick}
              subtitle={
                `${formatNumber(gpu?.memory_used_mb, 0)} / ` +
                `${formatNumber(gpu?.memory_total_mb, 0)} MiB`
              }
            />

            <MetricCard
              label="Power Draw"
              value={
                gpu?.power_draw_w == null
                  ? '—'
                  : `${formatNumber(gpu.power_draw_w, 1)} W`
              }
              icon={Zap}
            />

            <MetricCard
              label="Training Speed"
              value={formatNumber(eta?.steps_per_minute)}
              subtitle="Steps per minute — checkpoint estimate"
              icon={Activity}
            />

            <MetricCard
              label="Training Loss"
              value={formatNumber(metrics?.training_loss, 4)}
              icon={TrendingDown}
            />

            <MetricCard
              label="Validation Loss"
              value={formatNumber(metrics?.validation_loss, 4)}
              icon={Target}
            />

            <MetricCard
              label="Validation Token Accuracy"
              value={formatAccuracy(metrics?.eval_token_accuracy)}
              icon={Target}
            />
          </div>

          {/* GPU HARDWARE */}

          <section className="tm-panel">
            <h2>GPU Hardware Monitor</h2>

            <h3>{gpu?.name ?? 'GPU unavailable'}</h3>

            <p className="tm-muted">
              Driver: {currentSummary.gpu?.driver_version ?? '—'}
            </p>

            <div className="tm-progress-section">
              <div className="tm-between">
                <span>GPU Utilization</span>
                <strong>
                  {formatPercent(gpu?.gpu_utilization)}
                </strong>
              </div>

              <ProgressBar value={gpu?.gpu_utilization} />

              <div className="tm-between">
                <span>VRAM Usage</span>
                <strong>
                  {formatPercent(gpu?.memory_percent)}
                </strong>
              </div>

              <ProgressBar value={gpu?.memory_percent} />
            </div>

            <div className="tm-detail-grid">
              <div>
                <span>Free VRAM</span>
                <strong>
                  {formatNumber(gpu?.memory_free_mb, 0)} MiB
                </strong>
              </div>

              <div>
                <span>Fan Speed</span>
                <strong>
                  {formatPercent(gpu?.fan_speed_percent)}
                </strong>
              </div>

              <div>
                <span>GPU Clock</span>
                <strong>
                  {formatNumber(gpu?.graphics_clock_mhz, 0)} MHz
                </strong>
              </div>

              <div>
                <span>Memory Clock</span>
                <strong>
                  {formatNumber(gpu?.memory_clock_mhz, 0)} MHz
                </strong>
              </div>
            </div>
          </section>

          {/* TRAINING PROGRESS */}

          <section className="tm-panel">
            <div className="tm-between">
              <h2>Training Progress</h2>

              <strong className="tm-accent">
                {formatPercent(metrics?.progress)}
              </strong>
            </div>

            <p>{selectedModel}</p>

            <ProgressBar value={metrics?.progress} />

            <div className="tm-between tm-muted">
              <span>
                {metrics?.global_step ?? '—'} /
                {' '}{metrics?.max_steps ?? '—'} steps
              </span>

              <span>
                {metrics?.remaining_steps ?? '—'} remaining
              </span>
            </div>

            <div className="tm-detail-grid">
              <div>
                <span>Epoch</span>
                <strong>{formatNumber(metrics?.epoch)}</strong>
              </div>

              <div>
                <span>Seconds per step</span>
                <strong>
                  {formatNumber(eta?.seconds_per_step)} s
                </strong>
              </div>

              <div>
                <span>Learning Rate</span>
                <strong>
                  {metrics?.learning_rate?.toExponential(3) ?? '—'}
                </strong>
              </div>

              <div>
                <span>Gradient Norm</span>
                <strong>
                  {formatNumber(metrics?.grad_norm, 4)}
                </strong>
              </div>
            </div>

            <p className="tm-muted">
              Checkpoint: {
                metrics?.checkpoint
                  ?.split(/[\\/]/)
                  .filter(Boolean)
                  .pop() ?? '—'
              }
            </p>

            <small className="tm-muted">
              Saved at: {formatDate(metrics?.checkpoint_updated_at)}
            </small>

            <small className="tm-muted">
              Progress reflects saved checkpoints, not live steps.
            </small>
          </section>

          {/* ETA */}

          <section className="tm-panel">
            <div className="tm-heading">
              <Clock size={24} color={PURPLE} />
              <h2>Estimated Completion</h2>
            </div>

            <div className="tm-detail-grid">
              <div>
                <span>Estimated remaining</span>

                <strong className="tm-accent">
                  {formatDuration(estimatedRemaining)}
                </strong>
              </div>

              <div>
                <span>Estimated completion</span>
                <strong>{formatDate(completionTime)}</strong>
              </div>

              <div>
                <span>Checkpoint samples</span>
                <strong>{eta?.checkpoint_samples ?? '—'}</strong>
              </div>

              <div>
                <span>Saved remaining steps</span>
                <strong>{eta?.remaining_steps ?? '—'}</strong>
              </div>
            </div>

            {eta?.status === 'target_reached' && (
              <p className="tm-accent">
                Target steps reached. Final model saving
                is not verified.
              </p>
            )}

            <small className="tm-muted">
              ETA is based on checkpoint timestamps and may
              become stale if training pauses or stops.
            </small>
          </section>

          {/* TRAINING ANALYTICS */}

          <div className="tm-charts-grid">
            <AnalyticsChart
              title="Training Loss"
              data={history}
              series={[
                {
                  key: 'loss',
                  name: 'Training Loss',
                  color: PURPLE,
                },
              ]}
            />

            <AnalyticsChart
              title="Validation Loss"
              data={history}
              series={[
                {
                  key: 'eval_loss',
                  name: 'Validation Loss',
                  color: LIME,
                },
              ]}
            />

            <AnalyticsChart
              title="Token Accuracy (%)"
              data={accuracyHistory}
              series={[
                {
                  key: 'token_accuracy',
                  name: 'Training Accuracy',
                  color: PURPLE,
                },
                {
                  key: 'eval_token_accuracy',
                  name: 'Validation Accuracy',
                  color: LIME,
                },
              ]}
            />

            <AnalyticsChart
              title="Learning Rate"
              data={history}
              series={[
                {
                  key: 'learning_rate',
                  name: 'Learning Rate',
                  color: PURPLE,
                },
              ]}
            />

            <AnalyticsChart
              title="Gradient Norm"
              data={history}
              series={[
                {
                  key: 'grad_norm',
                  name: 'Gradient Norm',
                  color: LIME,
                },
              ]}
            />
          </div>

          {/* PROCESS MONITOR */}

          <section className="tm-panel">
            <div className="tm-heading">
              <Terminal size={24} color={PURPLE} />

              <h2>Training Processes</h2>
            </div>

            <p className="tm-muted">
              Detected Python processes: {processes.length}
            </p>

            {processes.length === 0 ? (
              <div className="tm-empty">
                {currentSummary.processes?.status === 'online'
                  ? 'No active training processes detected.'
                  : 'Process information unavailable.'}
              </div>
            ) : (
              <div className="tm-table-wrapper">
                <table className="tm-table">
                  <thead>
                    <tr>
                      <th>PID</th>
                      <th>Parent PID</th>
                      <th>Model</th>
                      <th>Device</th>
                      <th>CPU Avg.</th>
                      <th>RAM</th>
                      <th>Runtime</th>
                      <th>Status</th>
                    </tr>
                  </thead>

                  <tbody>
                    {processes.map(process => (
                      <tr key={process.pid}>
                        <td>{process.pid}</td>
                        <td>{process.parent_pid}</td>
                        <td>{process.model_name}</td>
                        <td>{process.device ?? '—'}</td>

                        <td>
                          {formatPercent(process.cpu_percent)}
                        </td>

                        <td>
                          {formatNumber(process.memory_mb, 0)} MiB
                        </td>

                        <td>
                          {formatDuration(process.elapsed_seconds)}
                        </td>

                        <td>{process.status}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            <small className="tm-muted">
              Related launcher and worker processes may belong
              to the same training session.
            </small>
          </section>

          {/* WARNINGS */}

          {[
            ...(currentSummary.failed_components ?? []),
            ...(currentSummary.model?.failed_components ?? []),
          ].length > 0 && (
            <section className="tm-panel tm-error">
              <h3>Unavailable Components</h3>

              <p>
                {[
                  ...(currentSummary.failed_components ?? []),
                  ...(currentSummary.model?.failed_components ?? []),
                ].join(', ')}
              </p>
            </section>
          )}

          {/* SAFETY */}

          <section className="tm-panel tm-safety">
            <ShieldCheck size={26} color={LIME} />

            <div>
              <h3>Read-only Monitoring</h3>

              <p className="tm-muted">
                No training started. No processes modified.
                No model weights loaded by this monitor.
              </p>

              <small className="tm-muted">
                Last update: {
                  formatDate(currentSummary.checked_at)
                }
              </small>
            </div>
          </section>
        </>
      )}
    </div>
  )
}
