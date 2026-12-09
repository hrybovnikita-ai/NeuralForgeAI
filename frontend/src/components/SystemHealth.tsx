import {
  Activity,
  AlertCircle,
  CheckCircle2,
  RefreshCw,
  Server,
} from 'lucide-react'
import type { LucideIcon } from 'lucide-react'
import type { HealthResponse, ModelVersion } from '../types'
import { latestModels } from '../modelUtils'
import {
  ActionButton,
  EmptyState,
  PageHeader,
  Panel,
  StatusChip,
} from './ui'

interface SystemHealthProps {
  health: HealthResponse | null
  backendOnline: boolean | null
  checkedAt: Date | null
  models: ModelVersion[]
  refreshing: boolean
  error: string
  onRefresh: () => void
}

export function SystemHealth({
  health,
  backendOnline,
  checkedAt,
  models,
  refreshing,
  error,
  onRefresh,
}: SystemHealthProps) {
  const latest = latestModels(models)
  return (
    <div className="page-stack">
      <PageHeader
        description="Live status and model inventory from the configured FastAPI backend."
        eyebrow="PLATFORM OPERATIONS"
        title="System health"
        action={
          <ActionButton
            disabled={refreshing}
            icon={RefreshCw}
            onClick={onRefresh}
            variant="secondary"
          >
            Refresh status
          </ActionButton>
        }
      />
      <div className="health-status-banner">
        <div
          className={`health-status-icon${backendOnline ? ' is-online' : backendOnline === false ? ' is-offline' : ''}`}
        >
          {backendOnline === false ? (
            <AlertCircle size={22} />
          ) : (
            <Activity size={22} />
          )}
        </div>
        <div>
          <span className="eyebrow">BACKEND API</span>
          <h3>
            {backendOnline === null
              ? 'Checking connection'
              : backendOnline
                ? 'NeuralForge API is healthy'
                : 'Backend is unreachable'}
          </h3>
          <p>
            {checkedAt
              ? `Last checked ${checkedAt.toLocaleTimeString()}`
              : 'Waiting for the first health response'}
          </p>
        </div>
        <StatusChip
          tone={
            backendOnline === true
              ? 'success'
              : backendOnline === false
                ? 'warning'
                : 'neutral'
          }
        >
          {health?.status ?? (backendOnline === false ? 'offline' : 'checking')}
        </StatusChip>
      </div>
      {error && (
        <div className="error-message page-error" role="alert">
          <AlertCircle size={16} />
          <span>{error}</span>
        </div>
      )}
      <div className="health-grid">
        <HealthCard
          detail={health?.status ?? 'No successful response yet'}
          icon={Server}
          label="FastAPI service"
          online={backendOnline === true}
          pending={backendOnline === null}
        />
        <HealthCard
          detail={health?.ai_engine ?? 'No engine status returned'}
          icon={Activity}
          label="AI Engine"
          online={health?.ai_engine === 'ready'}
          pending={backendOnline === null}
        />
        <HealthCard
          detail={`${latest.length} model${latest.length === 1 ? '' : 's'} with a saved version`}
          icon={CheckCircle2}
          label="Model registry"
          online={backendOnline === true}
          pending={refreshing}
        />
      </div>
      <Panel
        description="Model inventory loaded from GET /api/models"
        title="Backend resources"
      >
        {backendOnline === false ? (
          <EmptyState
            description="Start the FastAPI service and refresh to load live resources."
            icon={Server}
            title="Unable to reach the API"
          />
        ) : latest.length === 0 ? (
          <EmptyState
            description="The backend is reachable, but its registry currently contains no saved models."
            icon={Activity}
            title="No registered models"
          />
        ) : (
          <div className="health-resource-list">
            {latest.map((model) => (
              <div className="health-resource-row" key={model.id}>
                <span className="health-resource-icon">
                  <Activity size={16} />
                </span>
                <strong>{model.name}</strong>
                <span>v{model.version}</span>
                <span>{model.algorithm.replace('_', ' ')}</span>
                <StatusChip tone="success">Available</StatusChip>
              </div>
            ))}
          </div>
        )}
      </Panel>
    </div>
  )
}

function HealthCard({
  label,
  detail,
  online,
  pending,
  icon: Icon,
}: {
  label: string
  detail: string
  online: boolean
  pending: boolean
  icon: LucideIcon
}) {
  return (
    <article className="health-card">
      <div className="health-card-icon">
        <Icon size={18} />
      </div>
      <div className="health-card-copy">
        <span>{label}</span>
        <strong>{detail}</strong>
      </div>
      <span
        aria-label={pending ? 'Checking' : online ? 'Healthy' : 'Unavailable'}
        className={`health-indicator${pending ? ' is-pending' : online ? ' is-online' : ' is-offline'}`}
      />
    </article>
  )
}
