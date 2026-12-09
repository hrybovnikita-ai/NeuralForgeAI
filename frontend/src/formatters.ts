export function formatPercent(value: number | undefined): string {
  return value === undefined || !Number.isFinite(value)
    ? '—'
    : `${(value * 100).toFixed(1)}%`
}

export function formatLoss(value: number | undefined): string {
  return value === undefined || !Number.isFinite(value)
    ? '—'
    : value.toFixed(4)
}
