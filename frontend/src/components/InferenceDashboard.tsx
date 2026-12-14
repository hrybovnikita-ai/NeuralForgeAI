import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { motion } from 'framer-motion'
import { Activity, Box, Gauge, Play, RefreshCw, SlidersHorizontal, Square, Terminal } from 'lucide-react'
import { inferenceApi, type Benchmark, type Engine, type Output } from '../inferenceApi'
import { BenchmarkResults, CacheCalculator, GPUAnalytics } from './InferenceResources'
import './InferenceDashboard.css'

const defaults = {
  temperature: 0.7, top_p: 0.9, top_k: 40, max_new_tokens: 256,
  system: 'You are NeuralForge AI, a helpful multilingual AI assistant.',
}
const controls = [
  ['temperature', 'Temperature', 0, 2, 0.01],
  ['top_p', 'Top P', 0.01, 1, 0.01],
  ['top_k', 'Top K', 0, 200, 1],
] as const

type Action = 'Load' | 'Unload' | 'Stream' | 'Generate' | 'Benchmark'

export default function InferenceDashboard({ baseUrl, refreshInterval }: {
  baseUrl: string
  refreshInterval: number
}) {
  const api = useMemo(() => inferenceApi(baseUrl), [baseUrl])
  const [engine, setEngine] = useState<Engine>()
  const [selected, setSelected] = useState('')
  const [connectionError, setConnectionError] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState<Action>()
  const [prompt, setPrompt] = useState('')
  const [settings, setSettings] = useState(defaults)
  const [stream, setStream] = useState(true)
  const [mode, setMode] = useState<'Generate' | 'Benchmark'>('Generate')
  const [runs, setRuns] = useState(3)
  const [benchmarkTokens, setBenchmarkTokens] = useState(64)
  const [report, setReport] = useState<Benchmark>()
  const [text, setText] = useState('')
  const [result, setResult] = useState<Output>()
  const [notice, setNotice] = useState('')
  const monitor = useRef<AbortController | null>(null)
  const operation = useRef<AbortController | null>(null)

  const refresh = useCallback(async (initial = false) => {
    monitor.current?.abort()
    const controller = new AbortController()
    monitor.current = controller
    const { signal } = controller
    try {
      if (initial) {
        const summary = await api.summary(signal)
        if (!signal.aborted) setEngine(summary)
      } else {
        const updated = await api.refresh(signal)
        if (!signal.aborted) setEngine(old => old && { ...old, ...updated })
      }
      if (!signal.aborted) setConnectionError('')
    } catch (err) {
      if (!signal.aborted) setConnectionError((err as Error).message)
    } finally {
      if (monitor.current === controller) monitor.current = null
    }
  }, [api])

  const initialized = Boolean(engine)
  const pollingInterval = engine?.runtime.busy ? 2000 : refreshInterval * 1000
  useEffect(() => {
    const initial = !initialized ? setTimeout(() => void refresh(true), 0) : undefined
    const timer = setInterval(() => {
      if (!monitor.current) void refresh(!initialized)
    }, pollingInterval)
    return () => {
      clearTimeout(initial)
      clearInterval(timer)
      monitor.current?.abort()
      monitor.current = null
    }
  }, [refresh, pollingInterval, initialized])

  useEffect(() => {
    return () => {
      operation.current?.abort()
    }
  }, [])

  const modelId = selected || engine?.runtime.loaded_model || engine?.config.default_model || ''
  const model = engine?.models.find(item => item.model_id === modelId)
  const runtime = engine?.runtime
  const locked = Boolean(busy || runtime?.busy || connectionError)
  const benchmark = mode === 'Benchmark'

  async function run(action: Action) {
    if (operation.current || locked) return
    const controller = new AbortController()
    operation.current = controller
    const { signal } = controller
    setBusy(action)
    setError('')
    setNotice('')
    setSelected(modelId)
    const body = { ...settings, model_id: modelId, prompt: prompt.trim() }
    try {
      if (action === 'Load') {
        await api.load(modelId, signal)
        setNotice(modelId + ' loaded')
      } else if (action === 'Unload') {
        await api.unload(signal)
        setNotice('Model unloaded')
      } else if (action === 'Benchmark') {
        setReport(undefined)
        setReport(await api.benchmark({
          model_id: modelId, prompt: body.prompt, runs, max_new_tokens: benchmarkTokens,
        }, signal))
      } else {
        setText('')
        setResult(undefined)
        const output = action === 'Stream'
          ? await api.stream(body, signal, setText)
          : await api.generate(body, signal)
        setText(output.response)
        setResult(output)
      }
    } catch (err) {
      if (!signal.aborted) setError((err as Error).message)
    } finally {
      operation.current = null
      setBusy(undefined)
      if (!signal.aborted) void refresh()
    }
  }

  function stop() {
    operation.current?.abort()
    setNotice('Stream stopped')
    void refresh()
  }

  const retry = <button type="button" onClick={() => void refresh(!engine)}><RefreshCw /> Refresh</button>
  if (!engine || !runtime) return <div className="inf">
    <section className="inf-line">
      {connectionError ? <span role="alert">{connectionError}</span> : 'Connecting to inference engine…'}
      {retry}
    </section>
  </div>

  return <div className="inf inf-stack">
    <section className="inf-overview inf-stack">
      <div className="inf-line">
        <h3><Activity /> Inference Engine v{engine.health.version}</h3>
        <div className="inf-line">
          <span className={connectionError ? '' : 'inf-green'}>
            ● {connectionError ? 'Stale data' : engine.health.status} · {engine.config.device.toUpperCase()}
          </span>
          {retry}
        </div>
      </div>
      <div className="inf-stats">
        {[
          ['Requests', runtime.total_requests], ['Completed', runtime.completed_requests],
          ['Failed', runtime.error_requests ?? runtime.failed_requests],
          ['Cancelled', runtime.cancelled_requests ?? 0], ['Active', runtime.active_requests],
          ['Loaded model', runtime.loaded_model || 'None'],
        ].map(([name, value]) => <div key={name}><small>{name}</small><strong>{value}</strong></div>)}
      </div>
    </section>

    <section className="inf-stack">
      <div className="inf-line inf-model">
        <Box />
        <select aria-label="Inference model" value={modelId} disabled={!!busy}
          onChange={e => {
            setSelected(e.target.value)
            setText(''); setResult(undefined); setReport(undefined); setNotice(''); setError('')
          }}>
          {engine.models.map(item => <option key={item.model_id} value={item.model_id}>
            {item.name}{item.experimental ? ' · Experimental' : ''}{item.valid ? '' : ' · Unavailable'}
          </option>)}
        </select>
        <button disabled={locked || !model?.valid || runtime.loaded_model === modelId} onClick={() => void run('Load')}>
          {runtime.loaded_model === modelId ? 'Loaded' : runtime.loaded_model ? 'Switch model' : 'Load model'}
        </button>
        <button disabled={locked || !runtime.loaded_model} onClick={() => void run('Unload')}>Unload</button>
      </div>
      {!model?.valid && <span role="alert">{model?.errors.join(' · ') || 'Select an available model.'}</span>}
      {modelId === 'neuralforge-v3' && <small>
        Experimental base model. Responses may repeat or ignore instructions. For chat, try a Qwen model.
      </small>}
      {(error || connectionError) && <span role="alert">{error || connectionError}</span>}
      <small role="status">{busy ? busy + ' in progress…' : runtime.busy ? 'Engine busy' :
        notice || 'Generation and benchmarks automatically load the selected model.'}</small>
    </section>

    <form className="inf-grid" onSubmit={event => {
      event.preventDefault()
      void run(benchmark ? 'Benchmark' : stream ? 'Stream' : 'Generate')
    }}>
      <section className="inf-stack">
        <div className="inf-line">
          <div className="inf-tabs">
            {(['Generate', 'Benchmark'] as const).map(tab =>
              <button key={tab} type="button" disabled={!!busy} aria-pressed={mode === tab}
                onClick={() => setMode(tab)}>
                {tab === 'Generate' ? <Terminal /> : <Gauge />}{tab}
              </button>)}
          </div>
          {!benchmark && <label className="inf-switch"><input type="checkbox" checked={stream}
            disabled={!!busy} onChange={e => setStream(e.target.checked)} /> Stream</label>}
        </div>
        <label>Prompt
          <textarea rows={4} maxLength={engine.config.max_prompt_chars} required disabled={!!busy}
            placeholder="Ask the selected model a question…" value={prompt} onChange={e => setPrompt(e.target.value)} />
        </label>
        <div className="inf-line">
          <small>{prompt.length.toLocaleString()} / {engine.config.max_prompt_chars.toLocaleString()}</small>
          {/* Keep Stop distinct from Submit when abort resolves during click dispatch. */}
          {busy === 'Stream' ? <button key="stop" type="button" onClick={event => {
            event.preventDefault()
            stop()
          }}><Square /> Stop stream</button> :
            <button key="submit" type="submit" className="inf-primary" disabled={locked || !model?.valid || !prompt.trim()}>
              <Play /> {benchmark ? 'Run benchmark' : 'Run generation'}
            </button>}
        </div>
        {benchmark ? report ? <BenchmarkResults report={report} /> :
          <p>Run the same prompt multiple times to compare latency and time to first chunk.</p> :
          <div className="inf-stack">
            <div className="inf-line"><h3>Response</h3>
              {result && <small>{result.output_characters} characters · {result.elapsed_seconds} s
                {result.first_chunk_seconds != null && ' · First chunk ' + result.first_chunk_seconds + ' s'}</small>}
            </div>
            <div className="inf-output" aria-live="polite">{text || <small>{busy === 'Stream' || busy === 'Generate'
              ? 'Waiting for the model…' : result ? 'Empty response' : 'Generated text will appear here.'}</small>}</div>
          </div>}
      </section>
      <motion.section key={mode} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="inf-stack">
        <div className="inf-line">
          <h3><SlidersHorizontal /> {mode === 'Generate' ? 'Generation' : mode} settings</h3>
          <button type="button" disabled={!!busy} onClick={() => {
            if (benchmark) { setRuns(3); setBenchmarkTokens(64) }
            else setSettings(defaults)
          }}>Reset</button>
        </div>
        <fieldset className="inf-stack" disabled={!!busy}>
          <label>Max new tokens<input type="number" min={1} max={4096} required
            value={(benchmark ? benchmarkTokens : settings.max_new_tokens) || ''}
            onChange={e => benchmark ? setBenchmarkTokens(+e.target.value) :
              setSettings({ ...settings, max_new_tokens: +e.target.value })} /></label>
          {benchmark ? <>
            <label>Runs<input type="number" min={1} max={10} required value={runs || ''}
              onChange={e => setRuns(+e.target.value)} /></label>
            <small>Temperature is fixed at 0 for repeatable runs. Choose 1–10 runs.</small>
          </> : <>
            {controls.map(([key, label, min, max, step]) => <label key={key}>
              <span className="inf-line">{label}<b className="inf-purple">{settings[key]}</b></span>
              <input aria-label={label} type="range" min={min} max={max} step={step} value={settings[key]}
                onChange={e => setSettings({ ...settings, [key]: +e.target.value })} />
            </label>)}
            <label>System prompt<textarea rows={3} maxLength={16000} value={settings.system}
              onChange={e => setSettings({ ...settings, system: e.target.value })} /></label>
          </>}
        </fieldset>
      </motion.section>
    </form>
    <div className="inf-grid inf-resources">
      <GPUAnalytics data={engine.gpu} />
      <CacheCalculator api={api} model={modelId} />
    </div>
  </div>
}
