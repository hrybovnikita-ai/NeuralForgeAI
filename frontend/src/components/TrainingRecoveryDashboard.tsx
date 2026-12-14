import { useEffect, useState, useCallback } from 'react'
import {
  ShieldCheck,
  Database,
  RefreshCw,
  BrainCircuit,
  Activity,
  HardDrive,
  Copy,
  CheckCircle,
  AlertTriangle,
} from 'lucide-react'

import { NeuralForgeApi } from '../api'

import type {
  RecoveryStatus,
  RecoveryModel,
  RecoveryPlan,
  CheckpointInfo,
  CheckpointSummary,
  CheckpointValidationResult,
  TrainingSessionSummary,
} from '../trainingRecoveryTypes'

import './TrainingRecoveryDashboard.css'

const api = new NeuralForgeApi()

function checkpointName(path: string): string {
  return path.split(/[\\/]/).pop() || path
}

function errorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : 'Unknown error'
}

export default function TrainingRecoveryDashboard() {
  const [status, setStatus] =
    useState<RecoveryStatus | null>(null)

  const [checkpoints, setCheckpoints] =
    useState<CheckpointSummary | null>(null)

  const [sessions, setSessions] =
    useState<TrainingSessionSummary | null>(null)

  const [plan, setPlan] =
    useState<RecoveryPlan | null>(null)

  const [validation, setValidation] =
    useState<CheckpointValidationResult | null>(null)

  const [model, setModel] =
    useState<RecoveryModel>('qwen')

  const [targetSteps, setTargetSteps] =
    useState(1200)

  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [copied, setCopied] = useState(false)

  const loadData = useCallback(async () => {
    setLoading(true)
    setError('')

    try {
      const [statusData, checkpointData, sessionData] =
        await Promise.all([
          api.recoveryStatus(),
          api.recoveryCheckpoints(),
          api.recoverySessions(),
        ])

      setStatus(statusData)
      setCheckpoints(checkpointData)
      setSessions(sessionData)
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadData()
  }, [loadData])

  async function generatePlan() {
    setBusy(true)
    setError('')
    setPlan(null)
    setCopied(false)

    try {
      const result = await api.recoveryCreatePlan({
        model,
        target_steps: targetSteps,
      })

      setPlan(result)
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  async function validateCheckpoint(
    checkpoint: CheckpointInfo,
  ) {
    setBusy(true)
    setError('')
    setValidation(null)

    try {
      const result = await api.recoveryValidate({
        model_name: checkpoint.model_name,
        checkpoint_name: checkpointName(checkpoint.path),
      })

      setValidation(result)
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  const recoveryCommand = plan?.command
    .map(arg => "'" + arg.replace(/'/g, "'\\''") + "'")
    .join(' ') ?? ''

  async function copyCommand() {
    if (!recoveryCommand) return

    try {
      await navigator.clipboard.writeText(recoveryCommand)
      setCopied(true)
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  return (
    <div className="tr-dashboard">
      <header className="tr-header">
        <div>
          <h1>
            <ShieldCheck />
            Training Recovery
          </h1>

          <p>
            Checkpoint management and safe training recovery
          </p>
        </div>

        <button
          className="tr-button"
          onClick={loadData}
          disabled={loading || busy}
        >
          <RefreshCw size={17} />
          Refresh
        </button>
      </header>

      <div className="tr-notice">
        <ShieldCheck size={20} />
        Dry Run Mode — training is never started automatically.
        External training processes are not monitored.
      </div>

      {error && (
        <div className="tr-error" role="alert">
          <AlertTriangle size={18} />
          {error}
        </div>
      )}

      <div className="tr-stats">
        <div className="tr-card">
          <Database />
          <span>Total Checkpoints</span>
          <h2>{checkpoints?.total_checkpoints ?? '—'}</h2>
        </div>

        <div className="tr-card">
          <CheckCircle />
          <span>Structurally Complete</span>
          <h2>
            {checkpoints?.structurally_complete ?? '—'}
          </h2>
        </div>

        <div className="tr-card">
          <HardDrive />
          <span>Checkpoint Storage</span>
          <h2>
            {checkpoints
              ? `${(checkpoints.total_size_mb / 1024).toFixed(2)} GiB`
              : '—'}
          </h2>
        </div>

        <div className="tr-card">
          <Activity />
          <span>Recovery Engine</span>
          <h2>{status?.status ?? '—'}</h2>
          <small>{status?.version}</small>
        </div>
      </div>

      <section className="tr-panel">
        <h2>
          <BrainCircuit />
          Model Recovery
        </h2>

        <div className="tr-controls">
          <label>
            Model
            <select
              value={model}
              disabled={busy}
              onChange={event => {
                const value =
                  event.target.value as RecoveryModel

                setModel(value)
                setTargetSteps(
                  value === 'qwen' ? 1200 : 2000,
                )
                setPlan(null)
              }}
            >
              <option value="qwen">
                Qwen 2.5 1.5B LoRA v2
              </option>

              <option value="llm">
                NeuralForge LLM v3
              </option>
            </select>
          </label>

          <label>
            Target Steps
            <input
              type="number"
              min={1}
              max={1000000}
              step={1}
              value={targetSteps}
              disabled={busy}
              onChange={event => {
                setTargetSteps(Number(event.target.value))
                setPlan(null)
              }}
            />
          </label>

          <button
            className="tr-button tr-primary"
            onClick={generatePlan}
            disabled={
              busy ||
              loading ||
              !Number.isInteger(targetSteps) ||
              targetSteps < 1 ||
              targetSteps > 1000000
            }
          >
            {busy ? 'Processing...' : 'Generate Recovery Plan'}
          </button>
        </div>

        {plan && (
          <div className="tr-plan">
            <h3>{plan.model_name}</h3>

            <p>{checkpointName(plan.checkpoint)}</p>

            <span>Saved checkpoint progress</span>

            <h2>{plan.progress.toFixed(2)}%</h2>

            <div className="tr-progress">
              <div
                style={{
                  width: `${Math.min(100, Math.max(0, plan.progress))}%`,
                }}
              />
            </div>

            <div className="tr-plan-stats">
              <span>
                Saved: {plan.current_step}
              </span>

              <span>
                Target: {plan.target_steps}
              </span>

              <span>
                Remaining: {plan.remaining_steps}
              </span>
            </div>

            <h3>Recovery Command — Git Bash</h3>

            <pre>{recoveryCommand}</pre>

            <button
              className="tr-button"
              onClick={copyCommand}
            >
              {copied
                ? <CheckCircle size={17} />
                : <Copy size={17} />}
              {copied ? 'Copied' : 'Copy Command'}
            </button>

            {plan.warnings.map((warning, index) => (
              <p className="tr-warning" key={index}>
                {warning}
              </p>
            ))}
          </div>
        )}
      </section>

      <section className="tr-panel">
        <h2>
          <Database />
          Checkpoint Manager
        </h2>

        {loading && <p>Loading checkpoints...</p>}

        <div className="tr-table-wrapper">
          <table className="tr-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Checkpoint</th>
                <th>Step</th>
                <th>Size</th>
                <th>Structure</th>
                <th>Action</th>
              </tr>
            </thead>

            <tbody>
              {checkpoints?.checkpoints.map(checkpoint => (
                <tr key={checkpoint.path}>
                  <td>{checkpoint.model_name}</td>

                  <td>
                    {checkpointName(checkpoint.path)}
                  </td>

                  <td>
                    {checkpoint.step >= 0
                      ? checkpoint.step
                      : 'Unverified'}
                  </td>

                  <td>
                    {checkpoint.size_mb.toFixed(2)} MiB
                  </td>

                  <td>
                    <span
                      className={
                        checkpoint.complete
                          ? 'tr-success'
                          : 'tr-warning'
                      }
                    >
                      {checkpoint.complete
                        ? 'Complete'
                        : 'Unverified / Incomplete'}
                    </span>
                  </td>

                  <td>
                    <button
                      className="tr-button"
                      disabled={busy || loading}
                      onClick={() =>
                        validateCheckpoint(checkpoint)
                      }
                    >
                      Validate
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {!loading &&
          checkpoints?.checkpoints.length === 0 && (
            <p>No checkpoints found.</p>
          )}
      </section>

      {validation && (
        <section className="tr-panel">
          <h2>Checkpoint Validation</h2>

          <h3>
            {checkpointName(validation.path)}
          </h3>

          <p className={
            validation.valid
              ? 'tr-success'
              : 'tr-error'
          }>
            {validation.valid
              ? 'Validation passed'
              : 'Validation failed'}
          </p>

          <p>Step: {validation.step}</p>

          <pre>
            {JSON.stringify(validation.metadata, null, 2)}
          </pre>

          {validation.errors.map((item, index) => (
            <p className="tr-error" key={index}>
              {item}
            </p>
          ))}

          {validation.warnings.map((item, index) => (
            <p className="tr-warning" key={index}>
              {item}
            </p>
          ))}
        </section>
      )}

      <section className="tr-panel">
        <h2>
          <Activity />
          Training Sessions
        </h2>

        <p>
          Registered sessions: {sessions?.total_sessions ?? '—'}
        </p>

        {sessions?.sessions.length === 0 && (
          <p>No registered training sessions.</p>
        )}

        {sessions?.sessions.map(session => (
          <div className="tr-session" key={session.id}>
            <h3>{session.model_name}</h3>

            <span>{session.status}</span>

            <p>
              {session.current_step} / {session.target_steps}
            </p>

            <div className="tr-progress">
              <div
                style={{
                  width: `${Math.min(100, Math.max(0, session.progress))}%`,
                }}
              />
            </div>

            <p>{session.progress.toFixed(2)}%</p>

            {session.error && (
              <p className="tr-error">{session.error}</p>
            )}
          </div>
        ))}
      </section>
    </div>
  )
}
