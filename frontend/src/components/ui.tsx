import { ArrowRight, Database, Sparkles } from 'lucide-react'
import type { LucideIcon } from 'lucide-react'
import type { ButtonHTMLAttributes, ReactNode } from 'react'

interface PageHeaderProps {
  eyebrow?: string
  title: string
  description: string
  action?: ReactNode
}

export function PageHeader({
  eyebrow,
  title,
  description,
  action,
}: PageHeaderProps) {
  return (
    <div className="page-header">
      <div>
        {eyebrow && <span className="eyebrow">{eyebrow}</span>}
        <h2>{title}</h2>
        <p>{description}</p>
      </div>
      {action && <div className="page-header-action">{action}</div>}
    </div>
  )
}

interface PanelProps {
  title: string
  description?: string
  action?: ReactNode
  children: ReactNode
  className?: string
}

export function Panel({
  title,
  description,
  action,
  children,
  className = '',
}: PanelProps) {
  return (
    <section className={`panel ${className}`.trim()}>
      <div className="panel-heading">
        <div>
          <h3>{title}</h3>
          {description && <p>{description}</p>}
        </div>
        {action}
      </div>
      {children}
    </section>
  )
}

interface EmptyStateProps {
  title: string
  description: string
  icon?: LucideIcon
  actionLabel?: string
  onAction?: () => void
}

export function EmptyState({
  title,
  description,
  icon: Icon = Database,
  actionLabel,
  onAction,
}: EmptyStateProps) {
  return (
    <div className="empty-state">
      <div className="empty-state-icon">
        <Icon aria-hidden="true" size={22} />
      </div>
      <h3>{title}</h3>
      <p>{description}</p>
      {actionLabel && onAction && (
        <button className="button button-secondary" onClick={onAction} type="button">
          {actionLabel}
          <ArrowRight size={15} />
        </button>
      )}
    </div>
  )
}

interface ActionButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  icon?: LucideIcon
  variant?: 'primary' | 'secondary' | 'quiet'
}

export function ActionButton({
  children,
  icon: Icon,
  variant = 'primary',
  className = '',
  ...props
}: ActionButtonProps) {
  return (
    <button
      className={`button button-${variant} ${className}`.trim()}
      {...props}
    >
      {Icon && <Icon aria-hidden="true" size={16} />}
      {children}
    </button>
  )
}

interface MetricCardProps {
  label: string
  value: string
  detail: string
  icon: LucideIcon
  accent?: 'purple' | 'lime' | 'blue' | 'orange'
}

export function MetricCard({
  label,
  value,
  detail,
  icon: Icon,
  accent = 'purple',
}: MetricCardProps) {
  return (
    <article className={`metric-card accent-${accent}`}>
      <div className="metric-card-top">
        <span>{label}</span>
        <div className="metric-icon">
          <Icon aria-hidden="true" size={17} />
        </div>
      </div>
      <strong>{value}</strong>
      <span className="metric-detail">{detail}</span>
    </article>
  )
}

export function StatusChip({
  children,
  tone = 'neutral',
}: {
  children: ReactNode
  tone?: 'neutral' | 'success' | 'warning' | 'purple'
}) {
  return <span className={`status-chip tone-${tone}`}>{children}</span>
}

export function GradientIcon({ icon: Icon }: { icon: LucideIcon }) {
  return (
    <span className="gradient-icon">
      <Icon aria-hidden="true" size={18} />
      <Sparkles className="gradient-sparkle" size={10} />
    </span>
  )
}
