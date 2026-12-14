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
  const [run, setRun] = useState('')
  const [verify, setVerify] = useState<Record<string, unknown> | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)

  const refresh = async () => {
    try {
      setDashboard(await api.llmTrainingDashboard())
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

  const primary = dashboard?.runs.find(item => item.run_id === run) ?? dashboard?.runs[0]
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
  const devices = (gpu.devices ?? []) as Array<{ name: string; vram_used_pct: number;
    vram_free_gb: number; vram_total_gb: number; temperature_c: number | null; utilization_pct: number | null }>
  const active = dashboard?.active_training?.active === true
  const checkpoints: LlmCheckpointInfo[] = dashboard?.checkpoints ?? []

  return (
    <div className="page-stack">
      <Panel
        title="Training Dashboard"
        action={
          <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
            <StatusChip tone={active ? 'warning' : 'success'}>
              {active ? 'GPU job active' : 'No trainer detected'}
            </StatusChip>
            <ActionButton
              icon={RefreshCw}
              onClick={() => void refresh()}
              variant="quiet"
            >Refresh</ActionButton>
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
            <h3>GPU Resource Manager</h3>
            {devices.length === 0 && <p>GPU telemetry unavailable</p>}
            {devices.map((device, index) => (
              <div className="forge-meter" key={index}>
                <strong>{device.name}</strong> / {device.utilization_pct ?? '?'}% load / {device.temperature_c ?? '?'} C
                <p>{device.vram_free_gb} of {device.vram_total_gb} GiB free / {device.vram_used_pct}% used</p>
                <progress aria-label="VRAM used" max={100} value={device.vram_used_pct} />
              </div>
            ))}
            {dashboard?.active_training.processes.map(job =>
              <p key={String(job.pid)}>{String(job.kind)} / PID {String(job.pid)}</p>)}
            <div className="forge-tools">
              <label>Training run <select className="forge-button" value={primary?.run_id ?? ''}
                onChange={event => setRun(event.target.value)}>
                {dashboard?.runs.map(item => <option key={item.run_id}>{item.run_id}</option>)}
              </select></label>
              <span>{formatNum(metrics?.tokens_per_sec, 1)} tokens/s</span>
              <span>Validation loss {formatNum(metrics?.val_loss, 4)}</span>
            </div>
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
                    (gpu.vram_used_gb as number | undefined) ?? metrics?.vram_gb,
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
                      stroke="#a855f7"
                      dot={false}
                      name="loss"
                    />
                    <Line
                      yAxisId="right"
                      type="monotone"
                      dataKey="ppl"
                      stroke="#a3e635"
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
            <button className="forge-button" onClick={() => {
              void api.llmTrainingVerify('models/llm_v3/best.pt').then(setVerify)
                .catch(() => setError('Compatibility check failed.'))
            }}>Verify v3 best checkpoint on CPU</button>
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
                : 'Full verification has not run'}
            </p>
            <p>
              GPU availability estimate / <strong>{dashboard?.can_start_gpu_job ? 'capacity available' : 'busy or unknown'}</strong>
            </p>
          </>
        )}
      </Panel>
    </div>
  )
}
