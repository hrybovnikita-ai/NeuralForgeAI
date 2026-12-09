import { useState } from 'react'
import { Check, Info, PlugZap, Settings2 } from 'lucide-react'
import type { LucideIcon } from 'lucide-react'
import {
  ActionButton,
  PageHeader,
  Panel,
  StatusChip,
} from './ui'

interface SettingsProps {
  apiBaseUrl: string
  refreshInterval: number
  onSave: (apiBaseUrl: string, refreshInterval: number) => void
}

export function Settings({
  apiBaseUrl,
  refreshInterval,
  onSave,
}: SettingsProps) {
  const [url, setUrl] = useState(apiBaseUrl)
  const [interval, setInterval] = useState(String(refreshInterval))
  const [saved, setSaved] = useState(false)

  const save = () => {
    onSave(url.trim().replace(/\/+$/, ''), Number(interval))
    setSaved(true)
    window.setTimeout(() => setSaved(false), 2400)
  }

  return (
    <div className="page-stack">
      <PageHeader
        description="Configure how this browser connects to your local NeuralForge services."
        eyebrow="PREFERENCES"
        title="Settings"
      />
      <div className="settings-layout">
        <Panel
          description="Requests are sent directly from this browser to the configured API."
          title="API connection"
        >
          <label className="form-field" htmlFor="api-base-url">
            <span>API origin</span>
            <input
              autoComplete="url"
              id="api-base-url"
              onChange={(event) => {
                setUrl(event.currentTarget.value)
                setSaved(false)
              }}
              placeholder="Blank uses the current host and Vite proxy"
              type="url"
              value={url}
            />
            <small>
              Enter only the origin, for example http://127.0.0.1:8000. Leave
              blank to use this app&apos;s host.
            </small>
          </label>
          <label className="form-field settings-field" htmlFor="refresh-interval">
            <span>Health refresh interval</span>
            <select
              id="refresh-interval"
              onChange={(event) => {
                setInterval(event.currentTarget.value)
                setSaved(false)
              }}
              value={interval}
            >
              <option value="15">Every 15 seconds</option>
              <option value="30">Every 30 seconds</option>
              <option value="60">Every minute</option>
              <option value="120">Every 2 minutes</option>
            </select>
          </label>
          <div className="settings-save-row">
            <ActionButton icon={saved ? Check : PlugZap} onClick={save}>
              {saved ? 'Settings saved' : 'Save settings'}
            </ActionButton>
            {saved && <StatusChip tone="success">Applied</StatusChip>}
          </div>
        </Panel>
        <Panel
          description="Platform defaults and data handling"
          title="Workspace"
        >
          <div className="settings-info-list">
            <SettingsInfo
              icon={Settings2}
              label="Appearance"
              value="Dark engineering workspace"
            />
            <SettingsInfo
              icon={PlugZap}
              label="Inference"
              value="Local FastAPI backend"
            />
            <SettingsInfo
              icon={Info}
              label="Data handling"
              value="Dataset rows are kept in this browser session"
            />
          </div>
          <div className="privacy-note">
            <span className="live-indicator" />
            No hosted AI API is configured by default. Models and training run
            on your own backend.
          </div>
        </Panel>
      </div>
    </div>
  )
}

function SettingsInfo({
  icon: Icon,
  label,
  value,
}: {
  icon: LucideIcon
  label: string
  value: string
}) {
  return (
    <div className="settings-info-row">
      <span className="settings-info-icon">
        <Icon size={16} />
      </span>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  )
}
