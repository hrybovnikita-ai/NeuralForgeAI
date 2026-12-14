import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from 'react'
import {
  Check,
  Clipboard,
  MessageSquareText,
  Plus,
  RefreshCw,
  Send,
  Sparkles,
  Trash2,
  Zap,
  Square,
} from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import rehypeHighlight from 'rehype-highlight'
import remarkGfm from 'remark-gfm'
import { ApiError, NeuralForgeApi } from '../api'
import type {
  AIProvider,
  AIProviderStatus,
  AIUsageSnapshot,
  GenerationStreamEvent,
  TokenUsage,
} from '../types'
import './ChatStudio.css'
import 'highlight.js/styles/github-dark.css'

const HISTORY_STORAGE_KEY = 'neuralforge.chatHistory.v1'
const OUTPUT_BUDGET_STORAGE_KEY = 'neuralforge.chatOutputBudget.v1'
const MAX_CONVERSATIONS = 40
const DEFAULT_GEMINI_MODEL = 'models/gemini-3-flash-preview'
const DEFAULT_OUTPUT_BUDGET = 4096
const OUTPUT_BUDGET_OPTIONS = [512, 1024, 2048, 4096, 8192] as const

type MessageRole = 'user' | 'assistant'

interface ChatMessage {
  sources?: GenerationStreamEvent['sources']
  id: string
  role: MessageRole
  content: string
  createdAt: string
  provider?: AIProvider
  model?: string
  usage?: TokenUsage
  finishReason?: string
  truncationWarning?: string
  error?: string
}

interface ChatConversation {
  id: string
  title: string
  createdAt: string
  updatedAt: string
  messages: ChatMessage[]
}

interface ChatHistoryState {
  conversations: ChatConversation[]
  activeConversationId: string
}

interface LoadedChatHistory {
  state: ChatHistoryState
  error: string | null
}

interface LoadedOutputBudget {
  value: number
  error: string | null
}

interface ChatStudioProps {
  knowledgePrompt?: string
  initialModel?: string
  api: NeuralForgeApi
}

const LOCAL_MODEL_LABELS: Record<string, string> = {
  llm_v3: 'NeuralForge LLM v3',
  llm_v2_sft_model: 'NeuralForge LLM v2 SFT',
  llm_v2_sft_smoke_model: 'NeuralForge LLM v2 SFT (smoke)',
  'qwen2.5-1.5b-instruct': 'Qwen2.5-1.5B Instruct (local)',
  'qwen2.5-1.5b-lora': 'Qwen2.5-1.5B LoRA (local)',
  'qwen2.5-1.5b-lora-smoke': 'Qwen2.5-1.5B LoRA smoke (local)',
}

function localModelLabel(model: string): string {
  if (LOCAL_MODEL_LABELS[model]) return LOCAL_MODEL_LABELS[model]
  if (model.startsWith('llm_v3_sft')) {
    return `NeuralForge LLM v3 SFT (${model.replace(/^llm_v3_sft_?/, '') || 'default'})`
  }
  if (model.startsWith('llm_v2')) return `NeuralForge LLM v2 (${model})`
  if (model.startsWith('qwen')) return `${model} (local)`
  return model.replace(/^models\//, '')
}

const providerLabels: Record<AIProvider, string> = {
  gemini: 'Gemini',
  openai: 'OpenAI',
  local: 'Local LLM',
}

function createId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID()
  }
  return `${Date.now()}-${Math.random().toString(36).slice(2)}`
}

function createConversation(): ChatConversation {
  const now = new Date().toISOString()
  return {
    id: createId(),
    title: 'New conversation',
    createdAt: now,
    updatedAt: now,
    messages: [],
  }
}

function isUsage(value: unknown): value is TokenUsage {
  if (typeof value !== 'object' || value === null) return false
  const usage = value as Record<string, unknown>
  return ['input_tokens', 'output_tokens', 'total_tokens'].every(
    (key) =>
      usage[key] === null ||
      (typeof usage[key] === 'number' && Number.isFinite(usage[key])),
  ) &&
    (usage.thoughts_tokens === undefined ||
      usage.thoughts_tokens === null ||
      (typeof usage.thoughts_tokens === 'number' &&
        Number.isFinite(usage.thoughts_tokens)))
}

function isMessage(value: unknown): value is ChatMessage {
  if (typeof value !== 'object' || value === null) return false
  const message = value as Record<string, unknown>
  return (
    typeof message.id === 'string' &&
    (message.role === 'user' || message.role === 'assistant') &&
    typeof message.content === 'string' &&
    typeof message.createdAt === 'string' &&
    (message.usage === undefined || isUsage(message.usage)) &&
    (message.finishReason === undefined ||
      typeof message.finishReason === 'string') &&
    (message.truncationWarning === undefined ||
      typeof message.truncationWarning === 'string')
  )
}

function isConversation(value: unknown): value is ChatConversation {
  if (typeof value !== 'object' || value === null) return false
  const conversation = value as Record<string, unknown>
  return (
    typeof conversation.id === 'string' &&
    typeof conversation.title === 'string' &&
    typeof conversation.createdAt === 'string' &&
    typeof conversation.updatedAt === 'string' &&
    Array.isArray(conversation.messages) &&
    conversation.messages.every(isMessage)
  )
}

function loadChatHistory(): LoadedChatHistory {
  try {
    const stored = window.localStorage.getItem(HISTORY_STORAGE_KEY)
    if (!stored) {
      const conversation = createConversation()
      return {
        state: {
          conversations: [conversation],
          activeConversationId: conversation.id,
        },
        error: null,
      }
    }

    const parsed: unknown = JSON.parse(stored)
    if (
      typeof parsed !== 'object' ||
      parsed === null ||
      !('conversations' in parsed) ||
      !Array.isArray(parsed.conversations)
    ) {
      throw new Error('Stored chat history has an unsupported format.')
    }
    const conversations = parsed.conversations
      .filter(isConversation)
      .slice(0, MAX_CONVERSATIONS)
    const activeId =
      'activeConversationId' in parsed &&
      typeof parsed.activeConversationId === 'string' &&
      conversations.some(
        (conversation) => conversation.id === parsed.activeConversationId,
      )
        ? parsed.activeConversationId
        : conversations[0]?.id

    if (conversations.length > 0 && activeId) {
      return {
        state: { conversations, activeConversationId: activeId },
        error: null,
      }
    }
  } catch {
    const conversation = createConversation()
    return {
      state: {
        conversations: [conversation],
        activeConversationId: conversation.id,
      },
      error: 'Saved chat history could not be read. A new local chat was started.',
    }
  }

  const conversation = createConversation()
  return {
    state: {
      conversations: [conversation],
      activeConversationId: conversation.id,
    },
    error: null,
  }
}

function loadOutputBudget(): LoadedOutputBudget {
  try {
    const stored = window.localStorage.getItem(OUTPUT_BUDGET_STORAGE_KEY)
    if (stored === null) return { value: DEFAULT_OUTPUT_BUDGET, error: null }
    const value = Number(stored)
    if (OUTPUT_BUDGET_OPTIONS.some((budget) => budget === value)) {
      return { value, error: null }
    }
    return {
      value: DEFAULT_OUTPUT_BUDGET,
      error: 'The saved output budget was invalid; using 4,096 tokens.',
    }
  } catch (error) {
    return {
      value: DEFAULT_OUTPUT_BUDGET,
      error: `Output budget settings could not be read: ${getErrorMessage(error)}`,
    }
  }
}

function getErrorMessage(error: unknown): string {
  if (error instanceof ApiError) return error.message
  if (error instanceof Error) return error.message
  return 'An unexpected chat error occurred.'
}

function formatTokens(value: number | null | undefined): string {
  return typeof value === 'number' ? value.toLocaleString('en-US') : '—'
}

function conversationTitle(prompt: string): string {
  const singleLine = prompt.replace(/\s+/g, ' ').trim()
  return singleLine.length > 42 ? `${singleLine.slice(0, 39)}…` : singleLine
}

function renderUsage(usage?: TokenUsage) {
  if (!usage) return null
  const thoughts =
    typeof usage.thoughts_tokens === 'number'
      ? ` · ${formatTokens(usage.thoughts_tokens)} thinking`
      : ''
  return (
    <span className="chat-message-usage">
      {formatTokens(usage.input_tokens)} in · {formatTokens(usage.output_tokens)} out
      {thoughts} · {formatTokens(usage.total_tokens)} total
    </span>
  )
}

export function ChatStudio({ api, initialModel, knowledgePrompt }: ChatStudioProps) {
  const [loadedHistory] = useState(loadChatHistory)
  const [loadedOutputBudget] = useState(loadOutputBudget)
  const [chatState, setChatState] = useState(loadedHistory.state)
  const [historyNotice, setHistoryNotice] = useState(loadedHistory.error)
  const [maxOutputTokens, setMaxOutputTokens] = useState(loadedOutputBudget.value)
  const [settingsError, setSettingsError] = useState(loadedOutputBudget.error)
  const [provider, setProvider] = useState<AIProvider>(initialModel || knowledgePrompt !== undefined ? 'local' : 'gemini')
  const [useRag, setUseRag] = useState(knowledgePrompt !== undefined)
  const [ragStatus, setRagStatus] = useState<{ documents: number; embedding_model: string } | null>(
    null,
  )
  const [providers, setProviders] = useState<AIProviderStatus[]>([])
  const [providersLoading, setProvidersLoading] = useState(true)
  const [models, setModels] = useState<string[]>([])
  const [modelsByProvider, setModelsByProvider] = useState<
    Partial<Record<AIProvider, string>>
  >(initialModel ? { local: initialModel } : {})
  const [contextTurns, setContextTurns] = useState(0)
  const [modelRefresh, setModelRefresh] = useState(0)
  const [modelsLoading, setModelsLoading] = useState(true)
  const [modelsError, setModelsError] = useState('')
  const [providersError, setProvidersError] = useState('')
  const [usage, setUsage] = useState<AIUsageSnapshot>({})
  const [usageError, setUsageError] = useState('')
  const [draft, setDraft] = useState(knowledgePrompt ?? '')
  const [generating, setGenerating] = useState(false)
  const [generationError, setGenerationError] = useState('')
  const [generationNotice, setGenerationNotice] = useState('')
  const [copiedMessageId, setCopiedMessageId] = useState('')
  const controllerRef = useRef<AbortController | null>(null)
  const bottomRef = useRef<HTMLDivElement>(null)

  const activeConversation = useMemo(
    () =>
      chatState.conversations.find(
        (conversation) => conversation.id === chatState.activeConversationId,
      ) ?? chatState.conversations[0],
    [chatState],
  )
  const messages = useMemo(
    () => activeConversation?.messages ?? [],
    [activeConversation?.messages],
  )
  const selectedModel = modelsByProvider[provider] ?? ''
  const providerStatus = providers.find((item) => item.id === provider)
  const latestAssistantId = [...messages]
    .reverse()
    .find((message) => message.role === 'assistant')?.id

  const refreshUsage = useCallback(async () => {
    try {
      setUsage(await api.aiUsage())
      setUsageError('')
    } catch (error) {
      setUsageError(getErrorMessage(error))
    }
  }, [api])

  const loadProviders = useCallback(async () => {
    try {
      setProviders(await api.aiProviders())
      setProvidersError('')
    } catch (error) {
      setProviders([])
      setProvidersError(getErrorMessage(error))
    } finally {
      setProvidersLoading(false)
    }
  }, [api])

  useEffect(() => {
    let active = true
    void api
      .aiProviders()
      .then((result) => {
        if (active) {
          setProviders(result)
          setProvidersError('')
        }
      })
      .catch((error: unknown) => {
        if (active) {
          setProviders([])
          setProvidersError(getErrorMessage(error))
        }
      })
      .finally(() => {
        if (active) setProvidersLoading(false)
      })
    void api
      .ragStatus()
      .then((status) => {
        if (active) {
          setRagStatus({
            documents: status.documents,
            embedding_model: status.embedding_model,
          })
        }
      })
      .catch(() => {
        if (active) setRagStatus(null)
      })
    void api
      .aiUsage()
      .then((snapshot) => {
        if (active) {
          setUsage(snapshot)
          setUsageError('')
        }
      })
      .catch((error: unknown) => {
        if (active) setUsageError(getErrorMessage(error))
      })
    return () => {
      active = false
      controllerRef.current?.abort()
    }
  }, [api])

  useEffect(() => {
    let active = true
    void api
      .aiModels(provider)
      .then((availableModels) => {
        if (!active) return
        setModels(availableModels)
        setModelsError('')
        const preferred =
          provider === 'gemini'
            ? availableModels.find(
                (model) =>
                  model === DEFAULT_GEMINI_MODEL ||
                  model === 'gemini-3-flash-preview',
              )
            : undefined
        setModelsByProvider((current) => {
          const previous = current[provider]
          const selected =
              previous && availableModels.includes(previous)
                ? previous
                : preferred ?? availableModels[0] ?? ''
          return { ...current, [provider]: selected }
        })
      })
      .catch((error: unknown) => {
        if (!active) return
        setModels([])
        setModelsByProvider((current) => ({ ...current, [provider]: '' }))
        setModelsError(getErrorMessage(error))
      })
      .finally(() => {
        if (active) setModelsLoading(false)
      })
    return () => {
      active = false
    }
  }, [api, modelRefresh, provider])

  useEffect(() => {
    const timer = window.setTimeout(() => {
      try {
        window.localStorage.setItem(
          HISTORY_STORAGE_KEY,
          JSON.stringify(chatState),
        )
        setHistoryNotice(null)
      } catch {
        setHistoryNotice(
          'Chat history could not be saved in this browser. Free storage space and retry.',
        )
      }
    }, 250)
    return () => window.clearTimeout(timer)
  }, [chatState])

  const changeOutputBudget = (value: number) => {
    setMaxOutputTokens(value)
    try {
      window.localStorage.setItem(
        OUTPUT_BUDGET_STORAGE_KEY,
        String(value),
      )
      setSettingsError('')
    } catch (error) {
      setSettingsError(
        `Output budget settings could not be saved: ${getErrorMessage(error)}`,
      )
    }
  }

  useEffect(() => {
    bottomRef.current?.scrollIntoView?.({ behavior: 'smooth', block: 'end' })
  }, [activeConversation?.id, messages])

  const updateConversation = (
    conversationId: string,
    update: (conversation: ChatConversation) => ChatConversation,
  ) => {
    setChatState((current) => ({
      ...current,
      conversations: current.conversations.map((conversation) =>
        conversation.id === conversationId ? update(conversation) : conversation,
      ),
    }))
  }

  const stopGeneration = () => {
    if (!controllerRef.current) return
    controllerRef.current.abort()
    controllerRef.current = null
    setGenerating(false)
    setGenerationNotice('Generation stopped. The partial response was saved.')
  }

  const startGeneration = async (
    prompt: string,
    replaceMessageId?: string,
  ) => {
    if (!activeConversation || !selectedModel || generating) return
    const conversationId = activeConversation.id
    const assistantId = replaceMessageId ?? createId()
    const now = new Date().toISOString()
    const userMessage: ChatMessage = {
      id: createId(),
      role: 'user',
      content: prompt,
      createdAt: now,
    }
    const assistantMessage: ChatMessage = {
      id: assistantId,
      role: 'assistant',
      content: '',
      createdAt: now,
      provider,
      model: selectedModel,
    }

    updateConversation(conversationId, (conversation) => {
      const alreadyExists = conversation.messages.some(
        (message) => message.id === assistantId,
      )
      const updatedMessages = alreadyExists
        ? conversation.messages.map((message) =>
            message.id === assistantId ? assistantMessage : message,
          )
        : [...conversation.messages, userMessage, assistantMessage]
      return {
        ...conversation,
        title:
          conversation.messages.length === 0 && !replaceMessageId
            ? conversationTitle(prompt)
            : conversation.title,
        updatedAt: now,
        messages: updatedMessages,
      }
    })

    setGenerationError('')
    setGenerationNotice('')
    setGenerating(true)
    const controller = new AbortController()
    controllerRef.current = controller

    try {
      const messages = activeConversation.messages
      const end = replaceMessageId ? Math.max(0, messages.findIndex(m => m.id === replaceMessageId) - 1) : messages.length
      const context = contextTurns ? messages.slice(Math.max(0, end - contextTurns * 2), end)
        .filter(m => m.content).map(m => m.role + ': ' + m.content).join('\n').slice(-8000) : ''
      const budget = 100000 - prompt.length - 20
      await api.streamGeneration(
        {
          provider,
          model: selectedModel,
          prompt: context && budget > 0 ? context.slice(-budget) + '\nuser: ' + prompt + '\nassistant:' : prompt,
          max_tokens: maxOutputTokens,
          use_rag: useRag,
        },
        controller.signal,
        (event: GenerationStreamEvent) => {
          updateConversation(conversationId, (conversation) => ({
            ...conversation,
            updatedAt: new Date().toISOString(),
            messages: conversation.messages.map((message) => {
              if (message.id !== assistantId) return message
              if (event.type === 'sources') return { ...message, sources: event.sources }
              if (event.type === 'usage') {
                const finishReason = event.finish_reason ?? undefined
                const truncated =
                  event.truncated === true ||
                  finishReason === 'MAX_TOKENS' ||
                  finishReason === 'CONTINUATION'
                return {
                  ...message,
                  usage: event.usage,
                  finishReason,
                  truncationWarning: truncated
                    ? finishReason === 'CONTINUATION'
                      ? 'Gemini could not complete its continuation before the output limit. The response may be incomplete; increase the output budget or ask it to continue.'
                      : `Gemini reached the ${formatTokens(maxOutputTokens)}-token output limit. The response may be incomplete; increase the output budget and regenerate or ask it to continue.`
                    : undefined,
                }
              }
              if (event.type === 'snapshot') {
                return { ...message, content: event.text ?? '' }
              }
              return { ...message, content: message.content + (event.text ?? '') }
            }),
          }))
        },
      )
    } catch (error) {
      if (!controller.signal.aborted) {
        const message = getErrorMessage(error)
        updateConversation(conversationId, (conversation) => ({
          ...conversation,
          messages: conversation.messages.map((item) =>
            item.id === assistantId ? { ...item, error: message } : item,
          ),
        }))
      }
    } finally {
      if (controllerRef.current === controller) {
        controllerRef.current = null
        setGenerating(false)
        void refreshUsage()
      }
    }
  }

  const submitPrompt = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const prompt = draft.trim()
    if (!prompt || !selectedModel || generating) return
    setDraft('')
    void startGeneration(prompt)
  }

  const handleComposerKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      event.currentTarget.form?.requestSubmit()
    }
  }

  const createNewConversation = () => {
    stopGeneration()
    const conversation = createConversation()
    setChatState((current) => ({
      conversations: [conversation, ...current.conversations].slice(
        0,
        MAX_CONVERSATIONS,
      ),
      activeConversationId: conversation.id,
    }))
    setGenerationError('')
    setGenerationNotice('')
  }

  const selectConversation = (conversationId: string) => {
    if (conversationId === chatState.activeConversationId) return
    stopGeneration()
    setChatState((current) => ({
      ...current,
      activeConversationId: conversationId,
    }))
    setGenerationError('')
    setGenerationNotice('')
  }

  const deleteConversation = (conversationId: string) => {
    if (conversationId === activeConversation?.id) stopGeneration()
    setChatState((current) => {
      const conversations = current.conversations.filter(
        (conversation) => conversation.id !== conversationId,
      )
      const next = conversations.length > 0 ? conversations : [createConversation()]
      return {
        conversations: next,
        activeConversationId:
          current.activeConversationId === conversationId
            ? next[0].id
            : current.activeConversationId,
      }
    })
  }

  const changeProvider = (nextProvider: AIProvider) => {
    if (nextProvider === provider) return
    stopGeneration()
    setModelsLoading(true)
    setModelsError('')
    if (nextProvider !== 'local') setUseRag(false)
    setProvider(nextProvider)
    setGenerationError('')
    setGenerationNotice('')
  }

  const retryProviders = () => {
    setProvidersLoading(true)
    setProvidersError('')
    void loadProviders()
  }

  const retryModels = () => {
    setModelsLoading(true)
    setModelsError('')
    setModelRefresh((current) => current + 1)
  }

  const retryUsage = () => {
    setUsageError('')
    void refreshUsage()
  }

  const regenerate = (messageId: string) => {
    const index = messages.findIndex((message) => message.id === messageId)
    const prompt = messages
      .slice(0, index)
      .reverse()
      .find((message) => message.role === 'user')?.content
    if (prompt) void startGeneration(prompt, messageId)
  }

  const copyMessage = async (message: ChatMessage) => {
    try {
      await navigator.clipboard.writeText(message.content)
      setCopiedMessageId(message.id)
      window.setTimeout(() => setCopiedMessageId(''), 1400)
    } catch {
      setGenerationError('Clipboard access is unavailable in this browser.')
    }
  }

  const totalUsage = Object.values(usage).reduce(
    (total, providerUsage) => ({
      requests: total.requests + (providerUsage?.requests ?? 0),
      input_tokens: total.input_tokens + (providerUsage?.input_tokens ?? 0),
      output_tokens: total.output_tokens + (providerUsage?.output_tokens ?? 0),
      thoughts_tokens:
        (total.thoughts_tokens ?? 0) + (providerUsage?.thoughts_tokens ?? 0),
      total_tokens: total.total_tokens + (providerUsage?.total_tokens ?? 0),
    }),
    {
      requests: 0,
      input_tokens: 0,
      output_tokens: 0,
      thoughts_tokens: 0,
      total_tokens: 0,
    },
  )

  return (
    <section aria-label="AI Chat Studio" className="chat-studio">
      <header className="chat-studio-heading">
        <div>
          <span className="chat-eyebrow">
            <Sparkles aria-hidden="true" size={13} />
            NEURALFORGE INTELLIGENCE
          </span>
          <h2>AI Chat Studio</h2>
          <p>Chat Studio v2 / Stream replies from local and cloud models.</p>
        </div>
        <button
          className="chat-pill-button chat-new-button"
          onClick={createNewConversation}
          type="button"
        >
          <Plus aria-hidden="true" size={16} />
          New chat
        </button>
      </header>

      <div aria-label="Token usage analytics" className="chat-usage-grid">
        <article className="chat-usage-card">
          <span>API REQUESTS</span>
          <strong>{formatTokens(totalUsage.requests)}</strong>
          <small>Across all providers</small>
        </article>
        <article className="chat-usage-card">
          <span>INPUT TOKENS</span>
          <strong>{formatTokens(totalUsage.input_tokens)}</strong>
          <small>Prompt usage</small>
        </article>
        <article className="chat-usage-card">
          <span>OUTPUT TOKENS</span>
          <strong>{formatTokens(totalUsage.output_tokens)}</strong>
          <small>Visible response tokens</small>
        </article>
        <article className="chat-usage-card">
          <span>THINKING TOKENS</span>
          <strong>{formatTokens(totalUsage.thoughts_tokens)}</strong>
          <small>Gemini reasoning usage</small>
        </article>
        <article className="chat-usage-card chat-usage-total">
          <span>TOTAL TOKENS</span>
          <strong>{formatTokens(totalUsage.total_tokens)}</strong>
          <small>Current API process</small>
        </article>
      </div>

      {historyNotice && (
        <div className="chat-notice" role="status">
          {historyNotice}
        </div>
      )}
      {providersError && (
        <div className="chat-inline-error" role="alert">
          <span>Provider status unavailable: {providersError}</span>
          <button
            aria-label="Retry provider status"
            disabled={providersLoading}
            onClick={retryProviders}
            type="button"
          >
            <RefreshCw aria-hidden="true" size={14} />
            Retry connection
          </button>
        </div>
      )}
      {usageError && (
        <div className="chat-notice" role="status">
          <span>Usage analytics unavailable: {usageError}</span>
          <button onClick={retryUsage} type="button">
            Retry usage
          </button>
        </div>
      )}
      {settingsError && (
        <div className="chat-notice" role="status">
          {settingsError}
        </div>
      )}

      <div className="chat-layout">
        <aside aria-label="Chat history" className="chat-history-panel">
          <div className="chat-history-heading">
            <div>
              <span className="chat-section-kicker">YOUR WORKSPACE</span>
              <h3>Conversations</h3>
            </div>
            <span className="chat-history-count">{chatState.conversations.length}</span>
          </div>
          <button
            className="chat-history-new"
            onClick={createNewConversation}
            type="button"
          >
            <Plus aria-hidden="true" size={16} />
            Start a conversation
          </button>
          <div className="chat-history-list">
            {chatState.conversations.map((conversation) => (
              <div
                className={`chat-history-item${conversation.id === activeConversation?.id ? ' is-selected' : ''}`}
                key={conversation.id}
              >
                <button
                  aria-current={
                    conversation.id === activeConversation?.id ? 'page' : undefined
                  }
                  className="chat-history-select"
                  onClick={() => selectConversation(conversation.id)}
                  type="button"
                >
                  <MessageSquareText aria-hidden="true" size={15} />
                  <span>
                    <strong>{conversation.title}</strong>
                    <small>
                      {conversation.messages.length === 0
                        ? 'No messages yet'
                        : `${conversation.messages.length} messages`}
                    </small>
                  </span>
                </button>
                <button
                  aria-label={`Delete ${conversation.title}`}
                  className="chat-history-delete"
                  onClick={() => deleteConversation(conversation.id)}
                  title="Delete conversation"
                  type="button"
                >
                  <Trash2 aria-hidden="true" size={14} />
                </button>
              </div>
            ))}
          </div>
          <div className="chat-history-footer">
            <span className="chat-history-dot" />
            Saved locally in this browser
          </div>
        </aside>

        <section aria-label="Conversation" className="chat-conversation-panel">
          <div className="chat-controls">
            <label className="chat-select-field">
              <span>PROVIDER</span>
              <select
                aria-label="AI provider"
                onChange={(event) =>
                  changeProvider(event.target.value as AIProvider)
                }
                value={provider}
              >
                {(['gemini', 'openai', 'local'] as const).map((id) => (
                  <option key={id} value={id}>
                    {providerLabels[id]}
                  </option>
                ))}
              </select>
            </label>
            <label className="chat-select-field chat-model-select">
              <span>MODEL</span>
              <select
                aria-label="AI model"
                disabled={modelsLoading || models.length === 0}
                onChange={(event) =>
                  setModelsByProvider((current) => ({
                    ...current,
                    [provider]: event.target.value,
                  }))
                }
                value={selectedModel}
              >
                {models.length === 0 && (
                  <option value="">
                    {modelsLoading ? 'Discovering models…' : 'No models available'}
                  </option>
                )}
                {models.map((model) => (
                  <option key={model} value={model}>
                    {localModelLabel(model)}
                  </option>
                ))}
              </select>
            </label>
            <label className="chat-select-field chat-output-budget">
              <span>CHAT CONTEXT</span>
              <select aria-label="Previous turns" value={contextTurns}
                onChange={event => setContextTurns(Number(event.target.value))}>
                <option value={0}>Current prompt</option>
                <option value={1}>Last turn</option>
                <option value={4}>Last 4 turns</option>
              </select>
            </label>
            <label className="chat-select-field chat-output-budget">
              <span>LOCAL RAG</span>
              <select
                aria-label="Use local RAG"
                onChange={event => {
                  const enabled = event.target.value === 'on'
                  if (enabled && provider !== 'local' && !window.confirm('Send retrieved document excerpts to the selected cloud provider?')) return
                  setUseRag(enabled)
                }}
                value={useRag ? 'on' : 'off'}
              >
                <option value="off">Off</option>
                <option value="on">
                  On
                  {ragStatus
                    ? ` (${ragStatus.documents} docs · MiniLM)`
                    : ' (Hybrid search)'}
                </option>
              </select>
            </label>
            <label className="chat-select-field chat-output-budget">
              <span>MAX OUTPUT TOKENS</span>
              <select
                aria-label="Max output tokens"
                onChange={(event) =>
                  changeOutputBudget(Number(event.target.value))
                }
                value={maxOutputTokens}
              >
                {OUTPUT_BUDGET_OPTIONS.map((budget) => (
                  <option key={budget} value={budget}>
                    {budget.toLocaleString('en-US')} tokens
                  </option>
                ))}
              </select>
            </label>
            <div
              className={`chat-provider-status${providerStatus?.configured ? ' is-ready' : ''}`}
              role="status"
            >
              <span />
              {providerStatus
                ? providerStatus.configured
                  ? 'Ready'
                  : 'Setup needed'
                : providersLoading
                  ? 'Checking'
                  : providersError
                    ? 'Unavailable'
                    : 'Not found'}
            </div>
          </div>

          {(modelsError || (!modelsLoading && models.length === 0)) && (
            <div className="chat-inline-error" role="alert">
              <span>
                {modelsError ||
                  `No ${providerLabels[provider]} models were returned. Check provider setup and retry.`}
              </span>
              <button
                aria-label="Retry model discovery"
                disabled={modelsLoading}
                onClick={retryModels}
                type="button"
              >
                <RefreshCw aria-hidden="true" size={14} />
                Retry
              </button>
            </div>
          )}

          <div
            aria-live="polite"
            aria-relevant="additions text"
            className="chat-messages"
            role="log"
          >
            {messages.length === 0 ? (
              <div className="chat-empty-state">
                <div className="chat-empty-mark">
                  <Zap aria-hidden="true" size={22} />
                </div>
                <span className="chat-section-kicker">YOUR AI WORKSPACE</span>
                <h3>What are we building today?</h3>
                <p>
                  Ask a question, explore an idea, or switch providers without
                  leaving your conversation.
                </p>
                <div className="chat-prompt-suggestions">
                  {[
                    'Explain a complex idea in simple terms',
                    'Help me design a Python API',
                    'Review this code for edge cases',
                  ].map((prompt) => (
                    <button
                      key={prompt}
                      onClick={() => setDraft(prompt)}
                      type="button"
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((message) => (
                <article
                  className={`chat-message is-${message.role}`}
                  key={message.id}
                >
                  <div
                    aria-hidden="true"
                    className={`chat-message-avatar is-${message.role}`}
                  >
                    {message.role === 'assistant' ? (
                      <Sparkles size={15} />
                    ) : (
                      'YOU'
                    )}
                  </div>
                  <div className="chat-message-content">
                    <div className="chat-message-heading">
                      <strong>
                        {message.role === 'assistant'
                          ? 'NeuralForge'
                          : 'You'}
                      </strong>
                      {message.role === 'assistant' && message.provider && (
                        <span>
                          {providerLabels[message.provider]} ·{' '}
                          {message.model?.replace(/^models\//, '')}
                        </span>
                      )}
                    </div>
                    {message.content ? (
                      <div className="chat-markdown">
                        <ReactMarkdown
                          rehypePlugins={[rehypeHighlight]}
                          remarkPlugins={[remarkGfm]}
                        >
                          {message.content}
                        </ReactMarkdown>
                      </div>
                    ) : generating && message.id === latestAssistantId ? (
                      <div aria-label="Generating response" className="chat-typing">
                        <span />
                        <span />
                        <span />
                      </div>
                    ) : null}
                    {message.sources?.length === 0 && <p>No matching sources. This reply has no retrieved evidence.</p>}
                    {message.sources?.map(source => (
                      <details className="forge-meter" key={source.id}>
                        <summary>[Source {source.id}] {source.source} / {source.location}</summary>
                        <p>{source.text}</p>
                      </details>
                    ))}
                    {message.error && (
                      <p className="chat-message-error" role="alert">
                        {message.error}
                      </p>
                    )}
                    {message.truncationWarning && (
                      <p className="chat-truncation-warning" role="status">
                        {message.truncationWarning}
                      </p>
                    )}
                    <div className="chat-message-footer">
                      {renderUsage(message.usage)}
                      {message.role === 'assistant' &&
                        message.id === latestAssistantId && (
                          <div className="chat-message-actions">
                            <button
                              aria-label={
                                copiedMessageId === message.id
                                  ? 'Copied response'
                                  : 'Copy response'
                              }
                              disabled={!message.content}
                              onClick={() => void copyMessage(message)}
                              title="Copy response"
                              type="button"
                            >
                              {copiedMessageId === message.id ? (
                                <Check size={14} />
                              ) : (
                                <Clipboard size={14} />
                              )}
                              {copiedMessageId === message.id ? 'Copied' : 'Copy'}
                            </button>
                            <button
                              aria-label="Regenerate response"
                              disabled={generating}
                              onClick={() => regenerate(message.id)}
                              title="Regenerate response"
                              type="button"
                            >
                              <RefreshCw size={14} />
                              Regenerate
                            </button>
                          </div>
                        )}
                    </div>
                  </div>
                </article>
              ))
            )}
            <div ref={bottomRef} />
          </div>

          {(generationError || generationNotice) && (
            <div
              className={`chat-generation-alert${generationError ? ' is-error' : ''}`}
              role={generationError ? 'alert' : 'status'}
            >
              <span>{generationError || generationNotice}</span>
              <button
                aria-label="Dismiss message"
                onClick={() => {
                  setGenerationError('')
                  setGenerationNotice('')
                }}
                type="button"
              >
                Dismiss
              </button>
            </div>
          )}

          <form className="chat-composer" onSubmit={submitPrompt}>
            <label className="sr-only" htmlFor="chat-prompt">
              Message NeuralForge AI
            </label>
            <textarea
              id="chat-prompt"
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={handleComposerKeyDown}
              placeholder={
                models.length > 0
                  ? `Message ${providerLabels[provider]}…`
                  : 'Choose a configured provider to start chatting…'
              }
              rows={2}
              value={draft}
            />
            <div className="chat-composer-footer">
              <span>Enter to send · Shift + Enter for a new line</span>
              {generating ? (
                <button
                  aria-label="Stop generation"
                  className="chat-send-button is-stop"
                  onClick={stopGeneration}
                  type="button"
                >
                  <Square aria-hidden="true" fill="currentColor" size={13} />
                  Stop
                </button>
              ) : (
                <button
                  aria-label="Send message"
                  className="chat-send-button"
                  disabled={
                    !draft.trim() ||
                    !selectedModel ||
                    modelsLoading ||
                    providerStatus?.configured === false
                  }
                  type="submit"
                >
                  <Send aria-hidden="true" size={15} />
                  Send
                </button>
              )}
            </div>
          </form>

          <div className="chat-footer-meta">
            <span>{providerLabels[provider]} · {selectedModel || 'No model selected'}</span>
            <span>Responses may contain mistakes</span>
          </div>
        </section>
      </div>
    </section>
  )
}
