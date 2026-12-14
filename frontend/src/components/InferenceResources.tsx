import { useEffect, useState } from 'react'
import { Cpu, Layers3, Timer } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { Benchmark, Engine, inferenceApi } from '../inferenceApi'

export function BenchmarkResults({ report }: { report: Benchmark }) {
  return <div className="inf-stack">
    <h3><Timer /> {report.model_id} · {report.results.length} runs</h3>
    <div className="inf-line">
      <strong>{report.average_latency_seconds} s average</strong>
      <strong>{report.average_characters_per_second} chars/s</strong>
    </div>
    <ResponsiveContainer width="100%" height={180}>
      <BarChart data={report.results}>
        <CartesianGrid vertical={false} stroke="#303036" />
        <XAxis dataKey="run" tickFormatter={n => 'Run ' + n} />
        <YAxis width={50} unit="s" />
        <Tooltip contentStyle={{ background: '#151519', borderRadius: 15 }} cursor={{ fill: '#ffffff08' }} />
        <Bar name="Total latency" dataKey="elapsed_seconds" unit=" s" fill="#a855f7" radius={[6,6,0,0]} maxBarSize={38} />
        <Bar name="First chunk" dataKey="first_chunk_seconds" unit=" s" fill="#a3e635" radius={[6,6,0,0]} maxBarSize={38} />
      </BarChart>
    </ResponsiveContainer>
    <small className="inf-line"><span className="inf-purple">● Total latency</span><span className="inf-green">● First chunk</span></small>
  </div>
}

function metric(value: number | null, unit: string) {
  return value == null ? '—' : value.toLocaleString() + unit
}

export function GPUAnalytics({ data }: { data: Engine['gpu'] }) {
  const training = data.training.training_detected
  return <section className="inf-stack">
    <div className="inf-line">
      <h3><Cpu /> GPU analytics</h3>
      <small>{data.reserve_mb} MB reserved</small>
    </div>
    {data.gpu.gpus?.length ? data.gpu.gpus.map(gpu =>
      <div className="inf-stack" key={gpu.index}>
        <strong>{gpu.name}</strong>
        <div className="inf-line">
          <small>VRAM · {metric(gpu.memory_used_mb, ' MB')} / {metric(gpu.memory_total_mb, ' MB')}</small>
          <span className="inf-green">{metric(gpu.memory_free_mb, ' MB free')}</span>
        </div>
        <progress aria-label="VRAM used" value={gpu.memory_percent ?? undefined} max={100} />
        <div className="inf-line">
          <span>Compute <b>{metric(gpu.gpu_utilization, '%')}</b></span>
          <span>Temp <b>{metric(gpu.temperature_c, ' °C')}</b></span>
          <span>Power <b>{metric(gpu.power_draw_w, ' W')}</b></span>
        </div>
      </div>
    ) : <p>GPU telemetry unavailable. The engine checks device availability before each run.</p>}
    <small>{training == null ? 'Training state unknown' : training ? 'Training detected · GPU inference blocked' : 'No active training detected'}</small>
  </section>
}

export function CacheCalculator({ api, model }: {
  api: ReturnType<typeof inferenceApi>
  model: string
}) {
  const [sequence, setSequence] = useState('1024')
  const [batch, setBatch] = useState('1')
  const [bytes, setBytes] = useState('2')
  const [estimate, setEstimate] = useState<{ key: string; text: string }>()
  const key = new URLSearchParams({
    model_id: model, sequence_length: sequence, batch_size: batch, bytes_per_element: bytes,
  }).toString()
  const valid = Number.isInteger(+sequence) && +sequence >= 1 && +sequence <= 1048576 &&
    Number.isInteger(+batch) && +batch >= 1 && +batch <= 1024

  useEffect(() => {
    if (!valid || !model) return
    const controller = new AbortController()
    const timer = setTimeout(async () => {
      try {
        const result = await api.cache(new URLSearchParams(key), controller.signal)
        if (!controller.signal.aborted) setEstimate({ key, text: result.estimated_memory_mb + ' MB' })
      } catch (error) {
        if (!controller.signal.aborted) setEstimate({ key, text: (error as Error).message })
      }
    }, 250)
    return () => { clearTimeout(timer); controller.abort() }
  }, [api, key, model, valid])

  return <section className="inf-stack">
    <h3><Layers3 /> KV cache calculator</h3>
    <div className="inf-fields">
      <label>Sequence length<input type="number" min={1} max={1048576} value={sequence} onChange={e => setSequence(e.target.value)} /></label>
      <label>Batch size<input type="number" min={1} max={1024} value={batch} onChange={e => setBatch(e.target.value)} /></label>
      <label>Precision<select value={bytes} onChange={e => setBytes(e.target.value)}>
        {[1,2,4,8].map(size => <option key={size} value={size}>{size * 8} bit</option>)}
      </select></label>
    </div>
    <div className="inf-line">
      <small>Estimated cache · {model}</small>
      <output className="inf-green">{!valid ? 'Check input ranges' : estimate?.key === key ? estimate.text : 'Calculating…'}</output>
    </div>
    <small>Cache only. Model weights and working memory are excluded.</small>
  </section>
}
