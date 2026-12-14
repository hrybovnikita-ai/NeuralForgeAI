import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useState,
} from 'react'

import { AnimatePresence, motion } from 'framer-motion'
import { AlertCircle } from 'lucide-react'
import { ApiError, NeuralForgeApi } from './api'

import './App.css'

import { Navbar } from './components/Navbar'
import { Sidebar } from './components/Sidebar'

import type {
  DatasetSummary,
  HealthResponse,
  ModelVersion,
  PageId,
} from './types'

// ==========================================
// LAZY IMPORTS
// ==========================================

const Dashboard = lazy(() =>
  import('./components/Dashboard').then(module => ({
    default: module.Dashboard,
  })),
)

const EvaluationDashboard = lazy(() =>
  import('./components/EvaluationDashboard').then(module => ({
    default: module.EvaluationDashboard,
  })),
)

const InferenceDashboard = lazy(() => import('./components/InferenceDashboard'))

const TrainingMonitorDashboard = lazy(() =>
  import('./components/TrainingMonitorDashboard'),
)

const RAGEvaluationDashboard = lazy(() =>
  import('./components/RAGEvaluationDashboard'),
)

const TrainingRecoveryDashboard = lazy(() =>
  import('./components/TrainingRecoveryDashboard'),
)

const KnowledgeBase = lazy(() =>
  import('./components/KnowledgeBase'),
)

const ChatStudio = lazy(() =>
  import('./components/ChatStudio').then(module => ({
    default: module.ChatStudio,
  })),
)

const DatasetManager = lazy(() =>
  import('./components/DatasetManager').then(module => ({
    default: module.DatasetManager,
  })),
)

const ModelRegistry = lazy(() =>
  import('./components/ModelRegistry').then(module => ({
    default: module.ModelRegistry,
  })),
)

const ModelStudio = lazy(() =>
  import('./components/ModelStudio').then(module => ({
    default: module.ModelStudio,
  })),
)

const NetworkVisualization = lazy(() =>
  import('./components/NetworkVisualization').then(module => ({
    default: module.NetworkVisualization,
  })),
)

const PredictionPlayground = lazy(() =>
  import('./components/PredictionPlayground').then(module => ({
    default: module.PredictionPlayground,
  })),
)

const VisionStudio = lazy(() =>
  import('./components/VisionStudio').then(module => ({
    default: module.VisionStudio,
  })),
)

const Settings = lazy(() =>
  import('./components/Settings').then(module => ({
    default: module.Settings,
  })),
)

const SystemHealth = lazy(() =>
  import('./components/SystemHealth').then(module => ({
    default: module.SystemHealth,
  })),
)

const TrainingHistory = lazy(() =>
  import('./components/TrainingHistory').then(module => ({
    default: module.TrainingHistory,
  })),
)

const TrainingStudio = lazy(() =>
  import('./components/TrainingStudio').then(module => ({
    default: module.TrainingStudio,
  })),
)

// ==========================================
// PAGE INFORMATION
// ==========================================

const pageInfo: Record<
  PageId,
  { title: string; subtitle: string }
> = {
  overview: {
    title: 'Overview',
    subtitle: 'A real-time view of your local AI workspace',
  },

  'chat-studio': {
    title: 'AI Chat Studio',
    subtitle: 'One conversation space for Gemini, OpenAI, and local models',
  },

  knowledge: {
    title: 'Knowledge Base',
    subtitle: 'Manage local documents and explore retrieved evidence',
  },

  datasets: {
    title: 'Datasets',
    subtitle: 'Import, validate, and prepare training data',
  },

  'model-studio': {
    title: 'AI Model Studio',
    subtitle: 'Inspect model performance and feature signatures',
  },

  'training-studio': {
    title: 'Training Studio',
    subtitle: 'Configure and run local model experiments',
  },

  playground: {
    title: 'Prediction Playground',
    subtitle: 'Run inference against a saved model version',
  },

  'vision-studio': {
    title: 'Vision Studio',
    subtitle: 'Recognize handwritten digits with your local vision model',
  },

  registry: {
    title: 'Model Registry',
    subtitle: 'Browse persisted models and their versions',
  },

  history: {
    title: 'Training History',
    subtitle: 'Review metrics from completed model versions',
  },

  'training-recovery': {
    title: 'Training Recovery',
    subtitle: 'Checkpoint management and safe training recovery',
  },

  inference: {
    title: 'Inference Dashboard',
    subtitle: 'Generate text, inspect GPU memory and benchmark local models',
  },

  'training-monitor': {
    title: 'Training Monitor',
    subtitle: 'Real-time GPU monitoring and checkpoint analytics',
  },

  evaluation: {
    title: 'Model Evaluation',
    subtitle: 'Compare Qwen Base, LoRA v1, and LoRA v2',
  },

  'rag-evaluation': {
    title: 'RAG Evaluation',
    subtitle: 'Analyze multilingual retrieval quality',
  },

  network: {
    title: 'Neural Network',
    subtitle: 'Explore a saved PyTorch network architecture',
  },

  health: {
    title: 'System Health',
    subtitle: 'Monitor your FastAPI service and local model registry',
  },

  settings: {
    title: 'Settings',
    subtitle: 'Configure your local API connection',
  },
}

// ==========================================
// LOCAL STORAGE
// ==========================================

function storedApiUrl(): string {
  return (
    window.localStorage.getItem('neuralforge.apiBaseUrl') ??
    import.meta.env.VITE_API_BASE_URL ??
    ''
  )
}

function storedRefreshInterval(): number {
  const value = Number(
    window.localStorage.getItem('neuralforge.refreshInterval'),
  )

  return [15, 30, 60, 120].includes(value)
    ? value
    : 30
}

function apiErrorMessage(error: unknown): string {
  return error instanceof ApiError
    ? error.message
    : error instanceof Error
      ? error.message
      : 'An unexpected API error occurred.'
}

// ==========================================
// APPLICATION
// ==========================================

export default function App() {
  const [knowledgePrompt, setKnowledgePrompt] =
    useState<string>()

  const [chatModel, setChatModel] =
    useState<string>()

  const [visionModel, setVisionModel] =
    useState<'mnist' | 'cifar10' | 'transfer'>('mnist')

  const [activePage, setActivePage] =
    useState<PageId>('overview')

  const [collapsed, setCollapsed] =
    useState(false)

  const [mobileOpen, setMobileOpen] =
    useState(false)

  const [apiBaseUrl, setApiBaseUrl] =
    useState(storedApiUrl)

  const [refreshInterval, setRefreshInterval] =
    useState(storedRefreshInterval)

  const [health, setHealth] =
    useState<HealthResponse | null>(null)

  const [backendOnline, setBackendOnline] =
    useState<boolean | null>(null)

  const [healthError, setHealthError] =
    useState('')

  const [registryError, setRegistryError] =
    useState('')

  const [checkedAt, setCheckedAt] =
    useState<Date | null>(null)

  const [healthLoading, setHealthLoading] =
    useState(false)

  const [registryLoading, setRegistryLoading] =
    useState(true)

  const [models, setModels] =
    useState<ModelVersion[]>([])

  const [dataset, setDataset] =
    useState<DatasetSummary | null>(null)

  const [focusedModelId, setFocusedModelId] =
    useState('')

  // ========================================
  // API CLIENT
  // ========================================

  const api = useMemo(
    () => new NeuralForgeApi(apiBaseUrl),
    [apiBaseUrl],
  )

  // ========================================
  // HEALTH CHECK
  // ========================================

  const refreshHealth = useCallback(async () => {
    setHealthLoading(true)

    try {
      const result = await api.health()

      setHealth(result)
      setBackendOnline(result.status === 'healthy')
      setHealthError('')
      setCheckedAt(new Date())
    } catch (error) {
      setBackendOnline(false)
      setHealthError(apiErrorMessage(error))
      setCheckedAt(new Date())
    } finally {
      setHealthLoading(false)
    }
  }, [api])

  // ========================================
  // MODEL REGISTRY
  // ========================================

  const refreshRegistry = useCallback(async () => {
    setRegistryLoading(true)

    try {
      const latest = await api.listModels()

      const histories = await Promise.all(
        latest.map(model =>
          api.listVersions(model.name),
        ),
      )

      setModels(histories.flat())
      setRegistryError('')
    } catch (error) {
      setRegistryError(apiErrorMessage(error))
    } finally {
      setRegistryLoading(false)
    }
  }, [api])

  const refreshAll = useCallback(() => {
    void Promise.all([
      refreshHealth(),
      refreshRegistry(),
    ])
  }, [refreshHealth, refreshRegistry])

  // ========================================
  // AUTOMATIC REFRESH
  // ========================================

  useEffect(() => {
    const initialRefresh = window.setTimeout(
      refreshAll,
      0,
    )

    const timer = window.setInterval(
      refreshAll,
      refreshInterval * 1000,
    )

    return () => {
      window.clearTimeout(initialRefresh)
      window.clearInterval(timer)
    }
  }, [refreshAll, refreshInterval])

  // ========================================
  // SETTINGS
  // ========================================

  const saveSettings = (
    url: string,
    interval: number,
  ) => {
    window.localStorage.setItem(
      'neuralforge.apiBaseUrl',
      url,
    )

    window.localStorage.setItem(
      'neuralforge.refreshInterval',
      String(interval),
    )

    setApiBaseUrl(url)
    setRefreshInterval(interval)
  }

  // ========================================
  // NAVIGATION
  // ========================================

  const openPage = (page: PageId) => {
    if (page !== 'chat-studio') {
      setKnowledgePrompt(undefined)
    }

    setActivePage(page)
    setMobileOpen(false)
  }

  const handleModelSelect = (
    model: ModelVersion,
  ) => {
    setFocusedModelId(model.id)
    openPage('model-studio')
  }

  const handleModelTrained = () => {
    void refreshRegistry()
  }

  const isRefreshing =
    healthLoading || registryLoading

  // ========================================
  // APPLICATION LAYOUT
  // ========================================

  return (
    <div
      className={`app-shell${collapsed ? ' sidebar-collapsed' : ''}`}
    >
      <Sidebar
        activePage={activePage}
        collapsed={collapsed}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
        onNavigate={openPage}
        onToggle={() =>
          setCollapsed(value => !value)
        }
      />

      <div className="app-main">
        <Navbar
          backendOnline={backendOnline}
          onOpenMenu={() => setMobileOpen(true)}
          onOpenSettings={() => openPage('settings')}
          onRefresh={refreshAll}
          refreshing={isRefreshing}
          subtitle={pageInfo[activePage].subtitle}
          title={pageInfo[activePage].title}
        />

        {/* REGISTRY ERROR */}

        {registryError && (
          <div
            className="global-error"
            role="alert"
          >
            <AlertCircle size={16} />

            <span>
              Model registry unavailable: {registryError}
            </span>

            <button
              onClick={refreshRegistry}
              type="button"
            >
              Retry
            </button>
          </div>
        )}

        {/* HEALTH ERROR */}

        {healthError && (
          <div
            className="global-error"
            role="alert"
          >
            <AlertCircle size={16} />

            <span>
              API health check failed: {healthError}
            </span>

            <button
              disabled={healthLoading}
              onClick={() => void refreshHealth()}
              type="button"
            >
              Retry connection
            </button>
          </div>
        )}

        {/* MAIN CONTENT */}

        <main className="content-area">
          <AnimatePresence mode="wait">
            <motion.div
              animate={{ opacity: 1, y: 0 }}
              className="page-transition"
              exit={{ opacity: 0, y: -4 }}
              initial={{ opacity: 0, y: 8 }}
              key={activePage}
              transition={{
                duration: 0.18,
                ease: 'easeOut',
              }}
            >
              <Suspense
                fallback={
                  <div className="loading-panel">
                    <span className="spinner" />
                    <span>Loading workspace…</span>
                  </div>
                }
              >
                {/* OVERVIEW */}

                {activePage === 'overview' && (
                  <Dashboard
                    dataset={dataset}
                    models={models}
                    onNavigate={openPage}
                    registryLoading={registryLoading}
                  />
                )}

                {/* KNOWLEDGE BASE */}

                {activePage === 'knowledge' && (
                  <KnowledgeBase
                    api={api}
                    onChat={query => {
                      setKnowledgePrompt(query)
                      openPage('chat-studio')
                    }}
                  />
                )}

                {/* AI CHAT STUDIO */}

                {activePage === 'chat-studio' && (
                  <ChatStudio
                    knowledgePrompt={knowledgePrompt}
                    initialModel={chatModel}
                    api={api}
                  />
                )}

                {/* MODEL EVALUATION */}

                {activePage === 'evaluation' && (
                  <EvaluationDashboard api={api} />
                )}

                {/* RAG EVALUATION */}

                {activePage === 'rag-evaluation' && (
                  <RAGEvaluationDashboard api={api} />
                )}

                {/* TRAINING RECOVERY */}

                {activePage === 'training-recovery' && (
                  <TrainingRecoveryDashboard />
                )}

                {activePage === 'inference' && (
                  <InferenceDashboard baseUrl={apiBaseUrl} refreshInterval={refreshInterval} />
                )}

                {/* TRAINING MONITOR */}

                {activePage === 'training-monitor' && (
                  <TrainingMonitorDashboard />
                )}

                {/* DATASETS */}

                {activePage === 'datasets' && (
                  <DatasetManager
                    api={api}
                    dataset={dataset}
                    onNavigateToTraining={() =>
                      openPage('training-studio')
                    }
                    onValidated={setDataset}
                  />
                )}

                {/* MODEL STUDIO */}

                {activePage === 'model-studio' && (
                  <ModelStudio
                    initialModelId={focusedModelId}
                    models={models}
                    onNavigate={openPage}
                  />
                )}

                {/* TRAINING STUDIO */}

                {activePage === 'training-studio' && (
                  <TrainingStudio
                    api={api}
                    dataset={dataset}
                    onNavigateToDatasets={() =>
                      openPage('datasets')
                    }
                    onTrained={handleModelTrained}
                  />
                )}

                {/* PREDICTION PLAYGROUND */}

                {activePage === 'playground' && (
                  <PredictionPlayground
                    api={api}
                    dataset={dataset}
                    models={models}
                  />
                )}

                {/* VISION STUDIO */}

                {activePage === 'vision-studio' && (
                  <VisionStudio
                    initialTask={visionModel}
                    api={api}
                  />
                )}

                {/* MODEL REGISTRY */}

                {activePage === 'registry' && (
                  <ModelRegistry
                    api={api}
                    onOpen={model => {
                      if (
                        model === 'mnist' ||
                        model === 'cifar10' ||
                        model === 'transfer'
                      ) {
                        setVisionModel(model)
                        openPage('vision-studio')
                      } else {
                        setChatModel(model)
                        openPage('chat-studio')
                      }
                    }}
                    loading={registryLoading}
                    models={models}
                    onNavigate={openPage}
                    onSelectModel={handleModelSelect}
                  />
                )}

                {/* TRAINING HISTORY */}

                {activePage === 'history' && (
                  <TrainingHistory
                    loading={registryLoading}
                    models={models}
                  />
                )}

                {/* NEURAL NETWORK */}

                {activePage === 'network' && (
                  <NetworkVisualization
                    models={models}
                  />
                )}

                {/* SYSTEM HEALTH */}

                {activePage === 'health' && (
                  <SystemHealth
                    backendOnline={backendOnline}
                    checkedAt={checkedAt}
                    error={healthError}
                    health={health}
                    models={models}
                    onRefresh={refreshAll}
                    refreshing={isRefreshing}
                  />
                )}

                {/* SETTINGS */}

                {activePage === 'settings' && (
                  <Settings
                    apiBaseUrl={apiBaseUrl}
                    onSave={saveSettings}
                    refreshInterval={refreshInterval}
                  />
                )}
              </Suspense>
            </motion.div>
          </AnimatePresence>
        </main>

        {/* FOOTER */}

        <footer className="app-footer">
          <span>
            <span
              className={`status-dot${
                backendOnline
                  ? ' is-online'
                  : backendOnline === false
                    ? ' is-offline'
                    : ''
              }`}
            />

            {backendOnline
              ? 'Connected to local API'
              : 'Local API connection'}
          </span>

          <span>
            NeuralForge AI · Engineering workspace
          </span>
        </footer>
      </div>
    </div>
  )
}
