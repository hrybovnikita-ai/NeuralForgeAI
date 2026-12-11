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
      if (url.endsWith('/api/ai/providers')) {
        return jsonResponse([
          { id: 'gemini', configured: true },
          { id: 'openai', configured: false },
          { id: 'local', configured: true },
        ])
      }
      if (url.endsWith('/api/ai/providers/gemini/models')) {
        return jsonResponse(['models/gemini-3-flash-preview'])
      }
      if (url.endsWith('/api/ai/usage')) return jsonResponse({})
      if (url.endsWith('/api/vision/status')) {
        return jsonResponse({
          status: 'online',
          model: 'NeuralForge CNN v2',
          framework: 'PyTorch',
          device: 'cpu',
          classes: 10,
          input_size: [28, 28],
        })
      }
      if (url.endsWith('/api/vision/predict')) {
        return jsonResponse({
          model: 'NeuralForge CNN v2',
          filename: 'handwritten-seven.png',
          prediction: 7,
          confidence: 0.987,
          probabilities: {
            '0': 0.001,
            '1': 0.001,
            '2': 0.001,
            '3': 0.001,
            '4': 0.001,
            '5': 0.002,
            '6': 0.002,
            '7': 0.987,
            '8': 0.003,
            '9': 0.001,
          },
        })
      }
      if (url.endsWith('/api/vision/cifar10/status')) {
        return jsonResponse({
          status: 'online',
          available: true,
          model: 'NeuralForge ResNet-18 · CIFAR-10',
          framework: 'PyTorch',
          device: 'cpu',
          classes: 10,
          class_names: [
            'airplane',
            'automobile',
            'bird',
            'cat',
            'deer',
            'dog',
            'frog',
            'horse',
            'ship',
            'truck',
          ],
          input_size: [32, 32],
        })
      }
      if (url.endsWith('/api/vision/cifar10/predict')) {
        return jsonResponse({
          model: 'NeuralForge ResNet-18 · CIFAR-10',
          filename: 'cat.png',
          prediction: 3,
          class_name: 'cat',
          confidence: 0.91,
          probabilities: {
            airplane: 0.01,
            automobile: 0.01,
            bird: 0.01,
            cat: 0.91,
            deer: 0.01,
            dog: 0.01,
            frog: 0.01,
            horse: 0.01,
            ship: 0.01,
            truck: 0.01,
          },
        })
      }
      if (url.endsWith('/api/vision/cifar10/evaluate')) {
        return jsonResponse({
          samples: 10000,
          accuracy: 0.88,
          precision: 0.82,
          recall: 0.79,
          f1_score: 0.8,
          average: 'macro',
          per_class: {},
          confusion_matrix: Array.from({ length: 10 }, (_, row) =>
            Array.from({ length: 10 }, (_, column) => (row === column ? 9 : 0)),
          ),
        })
      }
      if (url.endsWith('/api/vision/transfer/status')) {
        return jsonResponse({
          status: 'online',
          available: true,
          model: 'NeuralForge MobileNetV3 Small · CIFAR-10',
          framework: 'PyTorch',
          device: 'cpu',
          classes: 10,
          class_names: [
            'airplane',
            'automobile',
            'bird',
            'cat',
            'deer',
            'dog',
            'frog',
            'horse',
            'ship',
            'truck',
          ],
          input_size: [96, 96],
        })
      }
      if (url.endsWith('/api/vision/transfer/predict')) {
        return jsonResponse({
          model: 'NeuralForge MobileNetV3 Small · CIFAR-10',
          filename: 'cat.png',
          prediction: 3,
          class_name: 'cat',
          confidence: 0.91,
          probabilities: {
            airplane: 0.01,
            automobile: 0.01,
            bird: 0.01,
            cat: 0.91,
            deer: 0.01,
            dog: 0.01,
            frog: 0.01,
            horse: 0.01,
            ship: 0.01,
            truck: 0.01,
          },
        })
      }
      if (url.endsWith('/api/vision/transfer/evaluate')) {
        return jsonResponse({
          samples: 10000,
          accuracy: 0.88,
          precision: 0.82,
          recall: 0.79,
          f1_score: 0.8,
          average: 'macro',
          per_class: {},
          confusion_matrix: Array.from({ length: 10 }, (_, row) =>
            Array.from({ length: 10 }, (_, column) => (row === column ? 9 : 0)),
          ),
        })
      }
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

  it('opens Chat Studio with the verified Gemini model selected', async () => {
    mockBackend()
    const user = userEvent.setup()
    render(<App />)
    await screen.findByText('No models registered yet')
    await user.click(screen.getByRole('button', { name: 'AI Chat Studio' }))

    expect(await screen.findByText('What are we building today?')).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'AI provider' })).toHaveValue('gemini')
    await waitFor(() =>
      expect(screen.getByRole('combobox', { name: 'AI model' })).toHaveValue(
        'models/gemini-3-flash-preview',
      ),
    )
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

  it('recognizes an uploaded digit through the vision API and records the result', async () => {
    const fetchMock = mockBackend()
    const user = userEvent.setup()
    render(<App />)
    await screen.findByText('No models registered yet')
    await user.click(screen.getByRole('button', { name: 'Vision Studio' }))

    expect(await screen.findByText('NeuralForge CNN v2')).toBeInTheDocument()
    const image = new File(['digit image'], 'handwritten-seven.png', {
      type: 'image/png',
    })
    await user.upload(screen.getByLabelText('Upload digit image'), image)
    await user.click(screen.getByRole('button', { name: 'Recognize digit' }))

    expect(await screen.findAllByText('98.7%')).toHaveLength(2)
    expect(screen.getByRole('img', { name: 'Digit probability chart' })).toBeInTheDocument()
    expect(screen.getByText('Prediction history')).toBeInTheDocument()
    expect(screen.getByText('Digit 7')).toBeInTheDocument()

    const predictionCall = fetchMock.mock.calls.find(([url]) =>
      String(url).endsWith('/api/vision/predict'),
    )
    expect(predictionCall?.[1]?.method).toBe('POST')
    expect(predictionCall?.[1]?.headers).not.toHaveProperty('Content-Type')
    expect(predictionCall?.[1]?.body).toBeInstanceOf(FormData)
    expect((predictionCall?.[1]?.body as FormData).get('file')).toBeInstanceOf(File)
  })

  it('classifies CIFAR-10 images and displays evaluation metrics', async () => {
    const fetchMock = mockBackend()
    const user = userEvent.setup()
    render(<App />)
    await screen.findByText('No models registered yet')
    await user.click(screen.getByRole('button', { name: 'Vision Studio' }))
    await screen.findByText('NeuralForge CNN v2')
    await user.click(screen.getByRole('button', { name: 'ResNet-18' }))

    expect(
      await screen.findByText('NeuralForge ResNet-18 · CIFAR-10'),
    ).toBeInTheDocument()
    const image = new File(['cifar image'], 'cat.png', { type: 'image/png' })
    await user.upload(screen.getByLabelText('Upload CIFAR-10 image'), image)
    await user.click(screen.getByRole('button', { name: 'Classify image' }))

    expect(await screen.findByText('PREDICTED CLASS')).toBeInTheDocument()
    expect(
      screen.getByRole('img', { name: 'CIFAR-10 class probability chart' }),
    ).toBeInTheDocument()
    expect(screen.getByText('CIFAR-10 · cat')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Run evaluation' }))
    expect(await screen.findByText('Confusion matrix')).toBeInTheDocument()
    expect(screen.getByText('88.0%')).toBeInTheDocument()
    expect(screen.getByRole('table', { name: 'CIFAR-10 confusion matrix' })).toBeInTheDocument()

    const predictionCall = fetchMock.mock.calls.find(([url]) =>
      String(url).endsWith('/api/vision/cifar10/predict'),
    )
    expect(predictionCall?.[1]?.method).toBe('POST')
    expect(predictionCall?.[1]?.headers).not.toHaveProperty('Content-Type')
    expect(predictionCall?.[1]?.body).toBeInstanceOf(FormData)
  })

  it('selects MobileNetV3 and uses its prediction and evaluation endpoints', async () => {
    const fetchMock = mockBackend()
    const user = userEvent.setup()
    render(<App />)
    await screen.findByText('No models registered yet')
    await user.click(screen.getByRole('button', { name: 'Vision Studio' }))
    await screen.findByText('NeuralForge CNN v2')
    await user.click(screen.getByRole('button', { name: 'MobileNetV3' }))

    expect(
      await screen.findByText('NeuralForge MobileNetV3 Small · CIFAR-10'),
    ).toBeInTheDocument()
    expect(screen.getByText('96 × 96 model input')).toBeInTheDocument()
    const image = new File(['cifar image'], 'cat.png', { type: 'image/png' })
    await user.upload(screen.getByLabelText('Upload CIFAR-10 image'), image)
    await user.click(screen.getByRole('button', { name: 'Classify image' }))

    expect(await screen.findByText('PREDICTED CLASS')).toBeInTheDocument()
    expect(screen.getByText('CIFAR-10 · cat')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Run evaluation' }))
    expect(await screen.findByText('Confusion matrix')).toBeInTheDocument()

    expect(
      fetchMock.mock.calls.some(([url]) =>
        String(url).endsWith('/api/vision/transfer/predict'),
      ),
    ).toBe(true)
    expect(
      fetchMock.mock.calls.some(([url]) =>
        String(url).endsWith('/api/vision/transfer/evaluate'),
      ),
    ).toBe(true)
  })
})
