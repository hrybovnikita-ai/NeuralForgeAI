import type { ModelVersion } from './types'

export function latestModels(models: ModelVersion[]): ModelVersion[] {
  const latest = new Map<string, ModelVersion>()
  for (const model of models) {
    const saved = latest.get(model.name)
    if (!saved || model.version > saved.version) latest.set(model.name, model)
  }
  return [...latest.values()].sort(
    (left, right) =>
      new Date(right.created_at).getTime() - new Date(left.created_at).getTime(),
  )
}

export function newestFirst(models: ModelVersion[]): ModelVersion[] {
  return [...models].sort((left, right) => {
    const timeDifference =
      new Date(right.created_at).getTime() - new Date(left.created_at).getTime()
    return timeDifference || right.version - left.version
  })
}

export function algorithmLabel(algorithm: ModelVersion['algorithm']): string {
  return algorithm === 'neural_network' ? 'Neural network' : 'Random Forest'
}
