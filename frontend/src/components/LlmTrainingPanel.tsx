import { useEffect, useMemo, useState } from 'react'
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Gauge,
  HardDrive,
  RefreshCw,
  ShieldCheck,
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
import type { LlmCheckpointInfo, LlmTrainingDashboard } from '../types'
import { NeuralForgeApi } from '../api'
import { ActionButton, Panel, StatusChip } from './ui'

interface LlmTrainingPanelProps {
  api: NeuralForgeApi
}

function formatNum(value: unknown, digits = 3): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—'
  return value.toFixed(digits)
}

export function LlmTrainingPanel({ api }: LlmTrainingPanelProps) {
  const [dashboard, setDashboard] = useState<LlmTrainingDashboard | null>(null)
  const [verify, setVerify] = useState<Record<string, unknown> | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)

  const refresh = async () => {
    try {
      const [dash, verification] = await Promise.all([
        api.llmTrainingDashboard(),
        api.llmTrainingVerify('models/llm_v3/best.pt').catch(() => null),
      ])
      setDashboard(dash)
      setVerify(verification)
      setError('')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load LLM training status.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    let active = true
    let timer: number | undefined
    const tick = async () => {
      if (!active) return
      await refresh()
      if (!active) return
      timer = window.setTimeout(() => void tick(), 2000)
    }
    void tick()
    return () => {
      active = false
      if (timer !== undefined) window.clearTimeout(timer)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api])

  const primary = dashboard?.runs?.[0]
  const metrics = primary?.metrics
  const history = useMemo(
    () =>
      (primary?.history ?? [])
        .filter((point) => typeof point.step === 'number')
        .map((point) => ({
          step: Number(point.step),
          loss:
            typeof point.train_loss === 'number'
              ? point.train_loss
              : typeof point.val_loss === 'number'
                ? point.val_loss
                : null,
          ppl: typeof point.perplexity === 'number' ? point.perplexity : null,
        })),
    [primary?.history],
  )

  const gpu = dashboard?.gpu ?? {}
  const active = dashboard?.active_training?.active === true
  const checkpoints: LlmCheckpointInfo[] = dashboard?.checkpoints ?? []

  return (
    <div className="page-stack">
      <Panel
        title="Local LLM training monitor"
        action={
          <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
            <StatusChip tone={active ? 'warning' : 'success'}>
              {active ? 'GPU job active' : 'GPU idle'}
            </StatusChip>
            <ActionButton
              icon={RefreshCw}
              label="Refresh"
              onClick={() => void refresh()}
              tone="ghost"
            />
          </div>
        }
      >
        {error && (
          <div className="inline-alert" role="alert">
            <AlertCircle size={16} />
            <span>{error}</span>
          </div>
        )}
        {loading && !dashboard ? (
          <p>Loading local training telemetry…</p>
        ) : (
          <>
            <div className="metric-grid">
              <div className="metric-card">
                <Gauge size={16} />
                <strong>{formatNum(metrics?.train_loss ?? metrics?.val_loss, 4)}</strong>
                <span>Loss</span>
              </div>
              <div className="metric-card">
                <Activity size={16} />
                <strong>{formatNum(metrics?.perplexity, 2)}</strong>
                <span>Perplexity</span>
              </div>
              <div className="metric-card">
                <HardDrive size={16} />
                <strong>
                  {formatNum(
                    (gpu.vram_allocated_gb as number | undefined) ?? metrics?.vram_gb,
                    2,
                  )}{' '}
                  GB
                </strong>
                <span>VRAM</span>
              </div>
              <div className="metric-card">
                <Activity size={16} />
                <strong>
                  {formatNum(
                    (gpu.utilization_pct as number | undefined) ??
                      metrics?.gpu_utilization_pct,
                    0,
                  )}
                  %
                </strong>
                <span>GPU util</span>
              </div>
              <div className="metric-card">
                <CheckCircle2 size={16} />
                <strong>
                  {metrics?.step ?? '—'}
                  {metrics?.max_steps ? ` / ${metrics.max_steps}` : ''}
                </strong>
                <span>Progress</span>
              </div>
              <div className="metric-card">
                <Gauge size={16} />
                <strong>{metrics?.eta_human ?? '—'}</strong>
                <span>ETA</span>
              </div>
            </div>

            {typeof metrics?.progress === 'number' && (
              <div className="progress-track" aria-label="Training progress">
                <span style={{ width: `${Math.round(metrics.progress * 100)}%` }} />
              </div>
            )}

            <div className="form-divider">
              <span>LOSS / PERPLEXITY</span>
              <span className="divider-line" />
            </div>
            {history.length > 0 ? (
              <div style={{ width: '100%', height: 220 }}>
                <ResponsiveContainer>
                  <LineChart data={history}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
                    <XAxis dataKey="step" />
                    <YAxis yAxisId="left" />
                    <YAxis yAxisId="right" orientation="right" />
                    <Tooltip />
                    <Line
                      yAxisId="left"
                      type="monotone"
                      dataKey="loss"
                      stroke="var(--accent, #2f6fed)"
                      dot={false}
                      name="loss"
                    />
                    <Line
                      yAxisId="right"
                      type="monotone"
                      dataKey="ppl"
                      stroke="var(--warning, #c27803)"
                      dot={false}
                      name="perplexity"
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <p>
                No live history yet. Metrics appear here during pretrain/SFT via
                `live_status.json`. Completed run summary is still shown above.
              </p>
            )}

            <div className="form-divider">
              <span>CHECKPOINT MANAGEMENT</span>
              <span className="divider-line" />
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Path</th>
                    <th>Step</th>
                    <th>Val loss</th>
                    <th>Size</th>
                    <th>Fingerprint</th>
                  </tr>
                </thead>
                <tbody>
                  {checkpoints.slice(0, 8).map((ckpt) => (
                    <tr key={ckpt.path}>
                      <td>{ckpt.path}</td>
                      <td>{ckpt.step ?? '—'}</td>
                      <td>{formatNum(ckpt.best_val_loss, 4)}</td>
                      <td>{formatNum(ckpt.size_mb, 1)} MB</td>
                      <td>
                        {ckpt.dataset_fingerprint ||
                          ckpt.tokenizer_fingerprint ||
                          'legacy'}
                      </td>
                    </tr>
                  ))}
                  {checkpoints.length === 0 && (
                    <tr>
                      <td colSpan={5}>No local LLM checkpoints found.</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>

            <div className="form-divider">
              <span>COMPATIBILITY</span>
              <span className="divider-line" />
            </div>
            <p>
              <ShieldCheck size={14} style={{ verticalAlign: 'middle' }} />{' '}
              {verify
                ? `Tokenizer OK · checkpoint compatible=${String(
                    (verify.checkpoint as { compatible?: boolean } | undefined)
                      ?.compatible ?? false,
                  )} · step=${String(
                    (verify.checkpoint as { step?: number } | undefined)?.step ?? '—',
                  )} · best_val_loss=${formatNum(
                    (verify.checkpoint as { best_val_loss?: number } | undefined)
                      ?.best_val_loss,
                    4,
                  )}`
                : 'Verification unavailable'}
            </p>
            <p>
              Concurrent GPU training is{' '}
              <strong>{dashboard?.can_start_gpu_job ? 'allowed' : 'blocked'}</strong>
              . Studio never starts a second GPU job while one is active.
            </p>
          </>
        )}
      </Panel>
    </div>
  )
}
