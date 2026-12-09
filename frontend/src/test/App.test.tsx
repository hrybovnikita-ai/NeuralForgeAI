import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import App from '../App'

function jsonResponse(body: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
  } as Response
}

function mockBackend() {
  const fetchMock = vi.fn(
    async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
      const url = String(input)
      if (url.endsWith('/api/health')) {
        return jsonResponse({ status: 'healthy', ai_engine: 'ready' })
      }
      if (url.endsWith('/api/models')) return jsonResponse([])
      if (url.includes('/api/datasets/validate')) {
        return jsonResponse({
          valid: true,
          rows: 5,
          feature_count: 1,
          features: ['signal'],
          classes: ['no', 'yes'],
        })
      }
      throw new Error(`Unexpected API request: ${init?.method ?? 'GET'} ${url}`)
    },
  )
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

describe('NeuralForge frontend', () => {
  beforeEach(() => {
    window.localStorage.clear()
  })

  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
  })

  it('shows live empty states instead of fabricated model metrics', async () => {
    mockBackend()
    render(<App />)

    expect(
      await screen.findByText('No models registered yet'),
    ).toBeInTheDocument()
    expect(screen.getByText('API connected')).toBeInTheDocument()
    expect(screen.getByText('No completed runs')).toBeInTheDocument()
  })

  it('imports a CSV and validates the real dataset request shape', async () => {
    const fetchMock = mockBackend()
    const user = userEvent.setup()
    render(<App />)
    await screen.findByText('No models registered yet')
    await user.click(screen.getByRole('button', { name: 'Datasets' }))
    await screen.findByText('Choose a CSV file')
    const file = new File(
      [
        'signal,label\n0,no\n1,yes\n0,no\n1,yes\n0,no\n',
      ],
      'signals.csv',
      { type: 'text/csv' },
    )
    await user.upload(screen.getByLabelText('Upload dataset CSV'), file)
    await user.click(await screen.findByRole('button', { name: 'Validate dataset' }))

    expect(
      await screen.findByText(/API validation passed/),
    ).toBeInTheDocument()
    const validateCall = fetchMock.mock.calls.find(([url]) =>
      String(url).endsWith('/api/datasets/validate'),
    )
    expect(validateCall?.[1]?.method).toBe('POST')
    expect(JSON.parse(String(validateCall?.[1]?.body))).toEqual({
      target: 'label',
      records: [
        { signal: 0, label: 'no' },
        { signal: 1, label: 'yes' },
        { signal: 0, label: 'no' },
        { signal: 1, label: 'yes' },
        { signal: 0, label: 'no' },
      ],
    })
  })

  it('surfaces backend connectivity failures and provides retry', async () => {
    const fetchMock = vi.fn().mockRejectedValue(new Error('Connection refused'))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)

    expect(await screen.findByText('API offline')).toBeInTheDocument()
    expect(
      await screen.findByText(/Model registry unavailable/),
    ).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Retry' })).toBeInTheDocument()
    await waitFor(() => expect(fetchMock).toHaveBeenCalled())
  })
})
