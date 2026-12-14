import { useEffect, useState } from 'react'
import type { NeuralForgeApi } from '../api'
import type { EvaluationReport, EvaluationReportIndex, EvaluationValidation } from '../evaluationTypes'
import './EvaluationDashboard.css'

const number = (value: number | null | undefined, percent = false) =>
  value == null ? '—' : percent ? `${(value * 100).toFixed(1)}%` : value.toFixed(3)

export function EvaluationDashboard({ api }: { api: NeuralForgeApi }) {
  const [index, setIndex] = useState<EvaluationReportIndex | null>(null)
  const [validation, setValidation] = useState<EvaluationValidation | null>(null)
  const [selected, setSelected] = useState('')
  const [report, setReport] = useState<EvaluationReport | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [reportLoading, setReportLoading] = useState(false)
  const [revision, setRevision] = useState(0)

  useEffect(() => {
    let active = true
    Promise.all([api.evaluationReports(), api.evaluationValidation()]).then(([list, checks]) => {
      if (!active) return
      setIndex(list)
      setValidation(checks)
      setSelected(current => list.reports.some(item => item.id === current) ? current : list.reports[0]?.id ?? '')
    }).catch(reason => { if (active) setError(reason instanceof Error ? reason.message : 'Could not load evaluations.') })
      .finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [api, revision])

  useEffect(() => {
    let active = true
    if (selected) {
      api.evaluationReport(selected).then(value => { if (active) setReport(value) })
        .catch(reason => { if (active) setError(reason instanceof Error ? reason.message : 'Could not load report.') })
        .finally(() => { if (active) setReportLoading(false) })
    }
    return () => { active = false }
  }, [api, selected, revision])

  return <section className="evaluation-dashboard" aria-label="Model Evaluation v2">
    <header className="evaluation-heading"><div><h2>Model Evaluation v2</h2>
      <p>Qwen Base · LoRA v1 · LoRA v2</p></div>
      <button type="button" disabled={loading} onClick={() => { setError(''); setLoading(true); setReport(null); setRevision(value => value + 1) }}>Refresh reports</button>
    </header>
    <p className="evaluation-notice">Training protection: this dashboard only reads reports and validates files. Inference is available through the CPU CLI after training completes.</p>
    {error && <p role="alert">{error}</p>}
    {loading && <p role="status">Loading evaluation data…</p>}
    {validation && <section className="evaluation-panel" aria-label="Validation">
      <h3>Dataset and checkpoints</h3>
      <p>{validation.dataset.error ?? `${validation.dataset.count} test examples · ${validation.dataset.duplicate_prompt_rows} duplicate prompts · ${validation.dataset.duplicate_template_rows} repeated templates`}</p>
      {Object.entries(validation.dataset.overlap ?? {}).map(([split, value]) => <p key={split}>{split}: {value.available ? `${value.prompt_overlap_rows} overlapping prompts, ${value.template_overlap_rows} overlapping templates` : 'split unavailable'}</p>)}
      <div className="evaluation-cards">{Object.entries(validation.checkpoints).map(([name, value]) => <article key={name}>
        <strong>{name}</strong><p>{value.valid ? 'Metadata and tensor layout valid' : 'Not ready'}</p>
        {value.errors.map(message => <p key={message}>{message}</p>)}
      </article>)}</div>
    </section>}
    {index && index.unreadable.length > 0 && <p role="alert">{index.unreadable.length} unreadable reports were skipped.</p>}
    {index && index.reports.length === 0 && <p>No evaluation reports yet. Run the documented comparison after training finishes.</p>}
    {index && index.reports.length > 0 && <label>Saved evaluation <select value={selected} onChange={event => { setSelected(event.target.value); setReport(null); setReportLoading(true); setError('') }}>
      {index.reports.map(item => <option key={item.id} value={item.id}>{new Date(item.created_at).toLocaleString()} · {item.status} · {item.model_count} models</option>)}
    </select></label>}
    {reportLoading && <p role="status">Loading report…</p>}
    {report && <>
      <p>Status: <strong>{report.status}</strong> · {report.dataset.count} examples · greedy generation · seed {report.generation.seed} · max {report.generation.max_new_tokens} tokens · {report.generation.device}</p>
      {report.error && <p role="alert">{report.error}</p>}
      <div className="evaluation-table" tabIndex={0} role="region" aria-label="Model comparison">
        <table><caption>Test dataset comparison (partial results remain labeled by report status)</caption>
          <thead><tr>{['Model', 'Exact accuracy', 'Token accuracy', 'Loss', 'Perplexity', 'Hallucination heuristic', 'Mean latency (s)', 'P95 latency (s)', 'Tokens/sec', 'Benchmark accuracy'].map(label => <th scope="col" key={label}>{label}</th>)}</tr></thead>
          <tbody>{report.models.map(model => <tr key={model.name}><th scope="row">{model.name}</th>
            <td>{number(model.metrics.accuracy, true)}</td><td>{number(model.metrics.token_accuracy, true)}</td>
            <td>{number(model.metrics.loss)}</td><td>{number(model.metrics.perplexity)}</td>
            <td>{number(model.hallucination.heuristic_rate, true)} ({model.hallucination.count} probes)</td>
            <td>{number(model.metrics.latency_mean_seconds)}</td><td>{number(model.metrics.latency_p95_seconds)}</td>
            <td>{number(model.metrics.tokens_per_second)}</td><td>{number(model.benchmarks.metrics.accuracy, true)}</td></tr>)}</tbody>
        </table>
      </div>
      <div className="evaluation-cards">{report.models.map(model => <article className="evaluation-panel" key={model.name}>
        <h3>{model.name}: languages</h3>{Object.entries(model.languages).map(([language, metrics]) => <p key={language}><strong>{language}</strong> · {metrics.count} examples · accuracy {number(metrics.accuracy, true)} · loss {number(metrics.loss)}</p>)}
      </article>)}</div>
      <details><summary>Methodology and dataset fingerprint</summary><p className="evaluation-hash">SHA-256: {report.dataset.sha256}</p>
        <ul>{report.limitations.map(item => <li key={item}>{item}</li>)}</ul>
        <p>Loss is weighted by reference tokens; prompt tokens are excluded. Tokens/sec uses generated token IDs, including any EOS, divided by generation time.</p>
      </details>
    </>}
  </section>
}
