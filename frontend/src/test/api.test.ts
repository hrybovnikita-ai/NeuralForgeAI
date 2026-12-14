import { describe, expect, it, vi } from 'vitest'
import { ApiError, NeuralForgeApi } from '../api'

function streamingResponse(chunks: string[], status = 200): Response {
  const encoder = new TextEncoder()
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk))
      controller.close()
    },
  })
  return { ok: status >= 200 && status < 300, status, body } as Response
}

describe('NeuralForge API streaming', () => {
  it('finishes and cancels the reader at done even if the connection stays open', async () => {
    const cancel = vi.fn()
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode('event: done\ndata: {}\n\n'))
      },
      cancel,
    })
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, status: 200, body }))
    await new NeuralForgeApi().streamGeneration(
      { provider: 'local', model: 'qwen', prompt: 'hello', max_tokens: 4 },
      new AbortController().signal, vi.fn(),
    )
    expect(cancel).toHaveBeenCalledOnce()
  })

  it('times out a pending API request with an actionable error', async () => {
    vi.useFakeTimers()
    vi.stubGlobal(
      'fetch',
      vi.fn(
        (_input: RequestInfo | URL, init?: RequestInit) =>
          new Promise<Response>((_resolve, reject) => {
            init?.signal?.addEventListener(
              'abort',
              () => reject(new DOMException('Aborted', 'AbortError')),
              { once: true },
            )
          }),
      ),
    )
    const request = new NeuralForgeApi().health()
    const rejection = expect(request).rejects.toMatchObject({
      name: 'ApiError',
      status: 408,
      message: expect.stringContaining('12 seconds'),
    })

    await vi.advanceTimersByTimeAsync(12_000)
    await rejection
    vi.useRealTimers()
  })

  it('parses split SSE events and dispatches text and usage', async () => {
    const api = new NeuralForgeApi('http://localhost:8000/')
    const body =
      'data: {"provider":"gemini","model":"models/gemini-3-flash-preview","type":"text","text":"Hello "}\r\n\r\n' +
      'data: {"provider":"gemini","model":"models/gemini-3-flash-preview","type":"text","text":"world"}\r\n\r\n' +
      'data: {"provider":"gemini","type":"usage","usage":{"input_tokens":2,"output_tokens":2,"thoughts_tokens":3,"total_tokens":7},"finish_reason":"MAX_TOKENS","truncated":true}\r\n\r\n' +
      'event: done\r\ndata: {}\r\n\r\n'
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        streamingResponse([body.slice(0, 37), body.slice(37, 125), body.slice(125)]),
      ),
    )
    const onEvent = vi.fn()

    await api.streamGeneration(
      {
        provider: 'gemini',
        model: 'models/gemini-3-flash-preview',
        prompt: 'hello',
        max_tokens: 64,
      },
      new AbortController().signal,
      onEvent,
    )

    expect(onEvent.mock.calls.map(([event]) => event.type)).toEqual([
      'text',
      'text',
      'usage',
    ])
    expect(onEvent.mock.calls[0][0].text).toBe('Hello ')
    expect(onEvent.mock.calls[2][0].usage?.total_tokens).toBe(7)
    expect(onEvent.mock.calls[2][0].usage?.thoughts_tokens).toBe(3)
    expect(onEvent.mock.calls[2][0].finish_reason).toBe('MAX_TOKENS')
    expect(onEvent.mock.calls[2][0].truncated).toBe(true)
    expect(fetch).toHaveBeenCalledWith(
      'http://localhost:8000/api/ai/stream',
      expect.objectContaining({ method: 'POST' }),
    )
  })

  it('rejects a stream that ends without the completion marker', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        streamingResponse([
          'data: {"type":"text","text":"partial"}\n\n',
        ]),
      ),
    )

    await expect(
      new NeuralForgeApi().streamGeneration(
        {
          provider: 'gemini',
          model: 'models/gemini-3-flash-preview',
          prompt: 'hello',
          max_tokens: 4096,
        },
        new AbortController().signal,
        vi.fn(),
      ),
    ).rejects.toMatchObject({
      name: 'ApiError',
      status: 0,
      message: expect.stringContaining('ended before generation completed'),
    })
  })

  it('turns an SSE error event into a sanitized API error', async () => {
    const api = new NeuralForgeApi()
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        streamingResponse([
          'event: error\ndata: {"status":502,"detail":"Provider unavailable"}\n\n',
        ]),
      ),
    )

    await expect(
      api.streamGeneration(
        {
          provider: 'gemini',
          model: 'models/gemini-3-flash-preview',
          prompt: 'hello',
          max_tokens: 64,
        },
        new AbortController().signal,
        vi.fn(),
      ),
    ).rejects.toMatchObject({
      name: 'ApiError',
      message: 'Provider unavailable',
      status: 502,
    } satisfies Partial<ApiError>)
  })
})
