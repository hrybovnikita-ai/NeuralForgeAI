import { Menu, RefreshCw, SlidersHorizontal } from 'lucide-react'

interface NavbarProps {
  title: string
  subtitle: string
  backendOnline: boolean | null
  refreshing: boolean
  onRefresh: () => void
  onOpenMenu: () => void
  onOpenSettings: () => void
}

export function Navbar({
  title,
  subtitle,
  backendOnline,
  refreshing,
  onRefresh,
  onOpenMenu,
  onOpenSettings,
}: NavbarProps) {
  const statusLabel =
    backendOnline === null
      ? 'Connecting'
      : backendOnline
        ? 'API connected'
        : 'API offline'

  return (
    <header className="topbar">
      <button
        aria-label="Open navigation"
        className="icon-button mobile-menu"
        onClick={onOpenMenu}
        type="button"
      >
        <Menu size={19} />
      </button>
      <div className="topbar-heading">
        <span className="eyebrow">NEURALFORGE / PLATFORM</span>
        <h1>{title}</h1>
        <p>{subtitle}</p>
      </div>
      <div className="topbar-actions">
        <span
          className={`connection-pill${backendOnline === true ? ' is-online' : ''}${backendOnline === false ? ' is-offline' : ''}`}
          role="status"
        >
          <span className="status-dot" />
          {statusLabel}
        </span>
        <button
          aria-label="Refresh backend data"
          className="icon-button topbar-refresh"
          disabled={refreshing}
          onClick={onRefresh}
          title="Refresh backend data"
          type="button"
        >
          <RefreshCw className={refreshing ? 'is-spinning' : ''} size={17} />
        </button>
        <button
          aria-label="Open settings"
          className="icon-button settings-shortcut"
          onClick={onOpenSettings}
          title="Settings"
          type="button"
        >
          <SlidersHorizontal size={17} />
        </button>
      </div>
    </header>
  )
}
