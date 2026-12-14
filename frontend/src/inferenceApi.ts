import type { GPUMonitorResponse } from './trainingMonitorTypes'

export interface Engine {
  health: { status: string; version: string }
  config: { default_model: string; device: string; max_prompt_chars: number }
  models: {
    model_id: string
    name: string
    experimental: boolean
    valid: boolean
    errors: string[]
  }[]
  runtime: {
    loaded_model: string | null
    busy: boolean
    total_requests: number
    active_requests: number
    completed_requests: number
    failed_requests: number
    cancelled_requests?: number
    error_requests?: number
  }
  gpu: {
    gpu: GPUMonitorResponse
    reserve_mb: number
    training: { training_detected: boolean | null }
  }
}

export interface Generation {
  model_id: string
  prompt: string
  system: string
  temperature: number
  max_new_tokens: number
  top_k: number
  top_p: number
}

export interface Output {
  response: string
  elapsed_seconds: number
  first_chunk_seconds?: number | null
  output_characters: number
}

export interface Benchmark {
  model_id: string
  average_latency_seconds: number
  average_characters_per_second: number
  results: { run: number; elapsed_seconds: number; first_chunk_seconds: number | null }[]
}

type StreamEvent =
  | { event: 'start' }
  | { event: 'chunk'; text: string }
  | { event: 'error'; message: string }
  | ({ event: 'complete' } & Output)

async function readStream(response: Response, update: (text: string) => void): Promise<Output> {
  if (!response.body) throw new Error('No response stream available.')
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let pending = ''
  try {
    while (true) {
      const { done, value } = await reader.read()
      pending += decoder.decode(value, { stream: !done })
      const frames = pending.split(/\r?\n\r?\n/)
      pending = done ? '' : frames.pop()!
      for (const frame of frames) {
        const data = frame.split(/\r?\n/).filter(line => line.startsWith('data:'))
          .map(line => line.slice(5)).join('\n')
        if (!data) continue
        const event: StreamEvent = JSON.parse(data)
        if (event.event === 'error') throw new Error(event.message)
        // The engine sends a cumulative snapshot, including token corrections.
        if (event.event === 'chunk') update(event.text)
        if (event.event === 'complete') return event
      }
      if (done) throw new Error('Stream closed before generation finished.')
    }
  } finally {
    await reader.cancel().catch(() => undefined)
    reader.releaseLock()
  }
}

export function inferenceApi(baseUrl: string) {
  const root = baseUrl.trim().replace(/\/+$/, '') + '/api/inference/'
  async function request(path: string, signal: AbortSignal, body?: object) {
    const response = await fetch(root + path, {
      signal,
      ...(body && {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      }),
    })
    if (!response.ok) {
      const { detail } = await response.json().catch(() => ({}))
      const message = Array.isArray(detail)
        ? detail.map(item => typeof item === 'string' ? item : item.msg).join(' · ')
        : detail
      throw new Error(message || 'Inference request failed (' + response.status + ')')
    }
    return response
  }

  async function json<T>(path: string, signal: AbortSignal, body?: object): Promise<T> {
    return (await request(path, signal, body)).json()
  }

  return {
    summary: (signal: AbortSignal) => json<Engine>('summary', signal),
    async refresh(signal: AbortSignal) {
      const [health, models, runtime, gpu] = await Promise.all([
        json<Engine['health']>('status', signal),
        json<Engine['models']>('models', signal),
        json<Engine['runtime']>('runtime', signal),
        json<Engine['gpu']>('gpu', signal),
      ])
      return { health, models, runtime, gpu }
    },
    cache: (params: URLSearchParams, signal: AbortSignal) =>
      json<{ estimated_memory_mb: number }>('cache?' + params, signal),
    load: (model_id: string, signal: AbortSignal) => json('load', signal, { model_id }),
    unload: (signal: AbortSignal) => json('unload', signal, {}),
    generate: (body: Generation, signal: AbortSignal) => json<Output>('generate', signal, body),
    async stream(body: Generation, signal: AbortSignal, update: (text: string) => void) {
      return readStream(await request('stream', signal, body), update)
    },
    benchmark: (body: Pick<Generation, 'model_id' | 'prompt' | 'max_new_tokens'> & { runs: number }, signal: AbortSignal) =>
      json<Benchmark>('benchmark', signal, body),
  }
}
