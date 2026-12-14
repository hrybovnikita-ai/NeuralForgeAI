import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { ApiError, NeuralForgeApi } from '../api'
import { ChatStudio } from '../components/ChatStudio'

const modelCatalog = {
  gemini: ['models/gemini-3-flash-preview', 'models/gemini-2.5-flash'],
  openai: ['gpt-4.1-mini'],
  local: ['llm_v2_sft_model'],
} as const

function createApi(): NeuralForgeApi {
  const api = new NeuralForgeApi()
  vi.spyOn(api, 'aiProviders').mockResolvedValue([
    { id: 'gemini', configured: true },
    { id: 'openai', configured: true },
    { id: 'local', configured: true },
  ])
  vi.spyOn(api, 'aiModels').mockImplementation(async (provider) => [
    ...modelCatalog[provider],
  ])
  vi.spyOn(api, 'aiUsage').mockResolvedValue({
    gemini: {
      requests: 1,
      input_tokens: 4,
      output_tokens: 3,
      total_tokens: 7,
    },
  })
  return api
}

describe('AI Chat Studio', () => {
  beforeEach(() => {
    window.localStorage.clear()
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText: vi.fn().mockResolvedValue(undefined) },
    })
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
    Reflect.deleteProperty(navigator, 'clipboard')
  })

  it('opens the registry selection without starting inference', async () => {
    const api = createApi()
    const stream = vi.spyOn(api, 'streamGeneration')
    render(<ChatStudio api={api} initialModel="llm_v2_sft_model" />)
    await waitFor(() => expect(screen.getByLabelText('AI model')).toHaveValue('llm_v2_sft_model'))
    expect(screen.getByLabelText('Previous turns')).toHaveValue('0')
    expect(stream).not.toHaveBeenCalled()
  })

  it('selects the verified Gemini default, streams Markdown, saves history, and regenerates', async () => {
    const api = createApi()
    const responses = [
      '**First response**\n\n```python\nprint("ok")\n```',
      'Second response',
    ]
    vi.spyOn(api, 'streamGeneration').mockImplementation(
      async (request, _signal, onEvent) => {
        const text = responses.shift() ?? 'No response'
        onEvent({
          type: 'text',
          provider: request.provider,
          model: request.model,
          text,
        })
        onEvent({
          type: 'usage',
          provider: request.provider,
          model: request.model,
          usage: {
            input_tokens: 4,
            output_tokens: 3,
            total_tokens: 7,
          },
        })
      },
    )
    const user = userEvent.setup()
    const writeText = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    })
    const view = render(<ChatStudio api={api} />)

    const modelSelect = await screen.findByRole('combobox', { name: 'AI model' })
    expect(screen.getByRole('combobox', { name: 'Max output tokens' })).toHaveValue(
      '4096',
    )
    expect(modelSelect).toHaveValue('models/gemini-3-flash-preview')

    await user.type(screen.getByLabelText('Message NeuralForge AI'), 'Explain this')
    await user.click(screen.getByRole('button', { name: 'Send message' }))
    expect(await screen.findByText('First response')).toBeInTheDocument()
    const highlightedCode = view.container.querySelector(
      '.chat-markdown code.language-python',
    )
    expect(highlightedCode?.textContent).toContain('print("ok")')

    const sendCall = vi.mocked(api.streamGeneration).mock.calls[0]
    expect(sendCall[0]).toMatchObject({
      provider: 'gemini',
      model: 'models/gemini-3-flash-preview',
      prompt: 'Explain this',
      max_tokens: 4096,
    })

    await user.click(screen.getByRole('button', { name: 'Regenerate response' }))
    expect(await screen.findByText('Second response')).toBeInTheDocument()
    expect(vi.mocked(api.streamGeneration)).toHaveBeenCalledTimes(2)
    expect(
      vi.mocked(api.streamGeneration).mock.calls[1][0].prompt,
    ).toBe('Explain this')

    await user.click(screen.getByRole('button', { name: 'Copy response' }))
    expect(writeText).toHaveBeenCalledWith('Second response')

    await waitFor(() => {
      const saved = JSON.parse(
        window.localStorage.getItem('neuralforge.chatHistory.v1') ?? '{}',
      ) as { conversations?: Array<{ messages: Array<{ content: string }> }> }
      expect(saved.conversations?.[0].messages.at(-1)?.content).toBe(
        'Second response',
      )
    })

    view.unmount()
    render(<ChatStudio api={api} />)
    expect(await screen.findByText('Second response')).toBeInTheDocument()
  })

  it('persists the selected output budget and warns when Gemini reaches it', async () => {
    const api = createApi()
    vi.spyOn(api, 'streamGeneration').mockImplementation(
      async (request, _signal, onEvent) => {
        onEvent({
          type: 'text',
          provider: request.provider,
          model: request.model,
          text: 'Partial response',
        })
        onEvent({
          type: 'usage',
          provider: request.provider,
          model: request.model,
          usage: {
            input_tokens: 12,
            output_tokens: 128,
            thoughts_tokens: 64,
            total_tokens: 204,
          },
          finish_reason: 'MAX_TOKENS',
          truncated: true,
        })
      },
    )
    const user = userEvent.setup()
    const view = render(<ChatStudio api={api} />)

    const budget = await screen.findByRole('combobox', {
      name: 'Max output tokens',
    })
    await user.selectOptions(budget, '2048')
    await waitFor(() =>
      expect(
        window.localStorage.getItem('neuralforge.chatOutputBudget.v1'),
      ).toBe('2048'),
    )
    await user.type(
      screen.getByLabelText('Message NeuralForge AI'),
      'Generate a long answer',
    )
    await user.click(screen.getByRole('button', { name: 'Send message' }))

    expect(
      await screen.findByText(/Gemini reached the 2,048-token output limit/),
    ).toBeInTheDocument()
    expect(screen.getByText(/64 thinking · 204 total/)).toBeInTheDocument()
    expect(vi.mocked(api.streamGeneration).mock.calls[0][0].max_tokens).toBe(
      2048,
    )

    view.unmount()
    render(<ChatStudio api={api} />)
    expect(
      await screen.findByRole('combobox', { name: 'Max output tokens' }),
    ).toHaveValue('2048')
  })

  it('switches providers and discovers each provider model list', async () => {
    const api = createApi()
    render(<ChatStudio api={api} />)
    const user = userEvent.setup()
    const providerSelect = await screen.findByRole('combobox', {
      name: 'AI provider',
    })
    const modelSelect = screen.getByRole('combobox', { name: 'AI model' })

    await user.selectOptions(providerSelect, 'openai')
    await waitFor(() => expect(modelSelect).toHaveValue('gpt-4.1-mini'))
    await user.selectOptions(providerSelect, 'local')
    await waitFor(() => expect(modelSelect).toHaveValue('llm_v2_sft_model'))

    expect(api.aiModels).toHaveBeenCalledWith('openai')
    expect(api.aiModels).toHaveBeenCalledWith('local')
  })

  it('shows connection and model errors with retry controls', async () => {
    const api = createApi()
    vi.spyOn(api, 'aiProviders')
      .mockRejectedValueOnce(new ApiError('FastAPI did not respond.', 408))
      .mockResolvedValue([
        { id: 'gemini', configured: true },
        { id: 'openai', configured: true },
        { id: 'local', configured: true },
      ])
    vi.spyOn(api, 'aiModels')
      .mockRejectedValueOnce(new ApiError('Model discovery timed out.', 408))
      .mockResolvedValue([...modelCatalog.gemini])
    const user = userEvent.setup()
    render(<ChatStudio api={api} />)

    await user.click(
      await screen.findByRole('button', { name: 'Retry provider status' }),
    )
    expect(await screen.findByText('Ready')).toBeInTheDocument()

    await user.click(
      await screen.findByRole('button', { name: 'Retry model discovery' }),
    )
    await waitFor(() =>
      expect(screen.getByRole('combobox', { name: 'AI model' })).toHaveValue(
        'models/gemini-3-flash-preview',
      ),
    )
    await user.type(
      screen.getByLabelText('Message NeuralForge AI'),
      'Check readiness',
    )
    expect(screen.getByRole('button', { name: 'Send message' })).toBeEnabled()
  })

  it('aborts an in-flight response when Stop is selected', async () => {
    const api = createApi()
    vi.spyOn(api, 'streamGeneration').mockImplementation(
      (_request, signal) =>
        new Promise((_resolve, reject) => {
          signal.addEventListener(
            'abort',
            () => reject(new DOMException('Aborted', 'AbortError')),
            { once: true },
          )
        }),
    )
    const user = userEvent.setup()
    render(<ChatStudio api={api} />)
    await user.type(
      await screen.findByLabelText('Message NeuralForge AI'),
      'Keep this short',
    )
    await user.click(screen.getByRole('button', { name: 'Send message' }))
    await user.click(await screen.findByRole('button', { name: 'Stop generation' }))

    expect(
      await screen.findByText('Generation stopped. The partial response was saved.'),
    ).toBeInTheDocument()
  })

  it('surfaces provider errors without losing the user prompt', async () => {
    const api = createApi()
    vi.spyOn(api, 'streamGeneration').mockRejectedValue(
      new ApiError('Gemini is temporarily unavailable.', 502),
    )
    const user = userEvent.setup()
    render(<ChatStudio api={api} />)
    await user.type(
      await screen.findByLabelText('Message NeuralForge AI'),
      'Retry this later',
    )
    await user.click(screen.getByRole('button', { name: 'Send message' }))

    const error = await screen.findByText('Gemini is temporarily unavailable.')
    expect(error).toHaveAttribute('role', 'alert')
    expect(
      screen.getByText('Retry this later', { selector: 'p' }),
    ).toBeInTheDocument()
  })
})
