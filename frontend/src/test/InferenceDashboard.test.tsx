import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import InferenceDashboard from '../components/InferenceDashboard'
import { inferenceApi } from '../inferenceApi'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

function setup() {
  const state = {
    health: { status: 'online', version: '2.0.0' },
    config: { default_model: 'local', device: 'cpu', max_prompt_chars: 16000 },
    models: [{ model_id: 'local', name: 'Local model', valid: true }],
    gpu: { gpu: { gpus: [] }, training: { training_detected: false }, reserve_mb: 1024 },
    runtime: { loaded_model: null as string | null, busy: false, total_requests: 0,
      completed_requests: 0, active_requests: 0, failed_requests: 0 },
  }
  const fetchMock = vi.fn(async (url: string, init: RequestInit) => {
    const path = new URL(url).pathname.split('/').pop()
    switch (path) {
      case 'summary': return Response.json(state)
      case 'status': return Response.json(state.health)
      case 'models': return Response.json(state.models)
      case 'runtime': return Response.json(state.runtime)
      case 'gpu': return Response.json(state.gpu)
      case 'cache': return Response.json({ estimated_memory_mb: 14 })
      case 'load': state.runtime.loaded_model = 'local'; return Response.json({})
      case 'unload': state.runtime.loaded_model = null; return Response.json({})
      case 'generate': return Response.json({ response: 'Done', elapsed_seconds: 1, output_characters: 4 })
      case 'benchmark': return Response.json({ model_id: 'local', results: [{ run: 1, elapsed_seconds: 1 }],
        average_latency_seconds: 1, average_characters_per_second: 42 })
      case 'stream': return new Response(new ReadableStream({
        start(controller) {
          controller.enqueue(new TextEncoder().encode('data: {"event":"chunk","text":"Partial"}\n\n'))
          init.signal?.addEventListener('abort', () => controller.error(new Error('aborted')))
        },
      }))
      default: throw new Error('Unexpected endpoint ' + path)
    }
  })
  vi.stubGlobal('fetch', fetchMock)
  const view = render(<InferenceDashboard baseUrl="http://localhost:9999/" refreshInterval={30} />)
  return { fetchMock, view }
}

it('manages the loaded model and updates cache estimates through the configured API', async () => {
  const { fetchMock } = setup()
  fireEvent.click(await screen.findByText('Load model'))
  await screen.findByText('Loaded')
  fireEvent.click(screen.getByText('Unload'))
  await screen.findByText('Load model')
  fireEvent.change(screen.getByLabelText('Batch size'), { target: { value: '5' } })
  await screen.findByText('14 MB')
  expect(fetchMock.mock.calls.some(([url]) => url.startsWith('http://localhost:9999/api/inference/cache?') &&
    url.includes('batch_size=5'))).toBe(true)
})

it('submits generation parameters and benchmark-specific settings', async () => {
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} unobserve() {} })
  const { fetchMock } = setup()
  fireEvent.change(await screen.findByLabelText('Prompt'), { target: { value: 'Test' } })
  fireEvent.click(screen.getByLabelText('Stream'))
  fireEvent.change(screen.getByLabelText('Temperature'), { target: { value: '0.3' } })
  fireEvent.click(screen.getByText('Run generation'))
  await screen.findByText('Done')
  const payload = (path: string) => JSON.parse(String(fetchMock.mock.calls.find(([url]) => url.endsWith(path))?.[1].body))
  expect(payload('/generate')).toMatchObject({ prompt: 'Test', temperature: 0.3, model_id: 'local' })
  fireEvent.click(screen.getByText('Benchmark'))
  fireEvent.change(screen.getByLabelText('Runs'), { target: { value: '1' } })
  fireEvent.click(screen.getByText('Run benchmark'))
  await screen.findByText('42 chars/s')
  expect(payload('/benchmark')).toEqual({ model_id: 'local', prompt: 'Test', runs: 1, max_new_tokens: 64 })
})

it.each(['stop', 'unmount'])('cancels the active stream on %s', async action => {
  const { fetchMock, view } = setup()
  fireEvent.change(await screen.findByLabelText('Prompt'), { target: { value: 'Test' } })
  fireEvent.click(screen.getByText('Run generation'))
  await screen.findByText('Partial')
  if (action === 'stop') {
    const stop = screen.getByText('Stop stream')
    expect(fireEvent.click(stop)).toBe(false)
    await screen.findByText('Stream stopped')
    expect(stop).not.toBeInTheDocument()
    expect(fetchMock.mock.calls.filter(([url]) => url.endsWith('/stream'))).toHaveLength(1)
    expect(screen.getByText('Partial')).toBeVisible()
  } else view.unmount()
  await waitFor(() => expect(fetchMock.mock.calls.find(([url]) => url.endsWith('/stream'))?.[1].signal?.aborted).toBe(true))
})

const body = { prompt: 'Test', model_id: 'local', temperature: 0, top_k: 1, top_p: 1, system: '', max_new_tokens: 12 }

it('decodes split UTF-8, CRLF boundaries and replacement frames', async () => {
  const data = 'event: chunk\r\ndata: {"event":"chunk","text":"🌍"}\r\n\r\n' +
    'data: {"event":"chunk","text":"world","replace":true}\n\ndata: {"event":"complete","response":"world"}\n\n'
  vi.stubGlobal('fetch', async () => new Response(new ReadableStream({
    start(controller) {
      for (const byte of new TextEncoder().encode(data)) controller.enqueue(Uint8Array.of(byte))
      controller.close()
    },
  })))
  const update = vi.fn()
  const output = await inferenceApi('').stream(body, new AbortController().signal, update)
  expect(update.mock.calls).toEqual([['🌍'], ['world']])
  expect(output.response).toBe('world')
})

it.each([
  [new Response('data: {"event":"error","message":"Model failed"}\n\n'), 'Model failed'],
  [new Response('data: {"event":"start"}\n\n'), 'Stream closed'],
  [Response.json({ detail: ['Training active'] }, { status: 503 }), 'Training active'],
])('surfaces stream errors', async (response, message) => {
  vi.stubGlobal('fetch', async () => response)
  await expect(inferenceApi('').stream(body, new AbortController().signal, vi.fn())).rejects.toThrow(message)
})
