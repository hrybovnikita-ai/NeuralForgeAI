import { useEffect, useState } from 'react'
import {
  Activity,
  Target,
  Search,
  Zap,
  Play,
  RefreshCw,
} from 'lucide-react'
import type { NeuralForgeApi } from '../api'
import type {
  RagEvaluationReport,
  RagReportIndex,
} from '../ragEvaluationTypes'
import './RAGEvaluationDashboard.css'

interface Props {
  api: NeuralForgeApi
}

const percent = (value: number) =>
  `${(value * 100).toFixed(2)}%`

export function RAGEvaluationDashboard({ api }: Props) {
  const [index, setIndex] = useState<RagReportIndex | null>(null)
  const [report, setReport] = useState<RagEvaluationReport | null>(null)
  const [selected, setSelected] = useState('')
  const [topK, setTopK] = useState(3)
  const [loading, setLoading] = useState(true)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState('')
  const [revision, setRevision] = useState(0)

  useEffect(() => {
    let active = true

    api.ragEvaluationReports()
      .then(data => {
        if (!active) return

        setIndex(data)
        setSelected(current =>
          data.reports.some(item => item.id === current)
            ? current
            : data.reports[0]?.id ?? ''
        )
      })
      .catch(reason => {
        if (active) setError(String(reason))
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => {
      active = false
    }
  }, [api, revision])

  useEffect(() => {
    if (!selected) return

    let active = true

    api.ragEvaluationReport(selected)
      .then(data => {
        if (active) setReport(data)
      })
      .catch(reason => {
        if (active) setError(String(reason))
      })

    return () => {
      active = false
    }
  }, [api, selected, revision])

  const runEvaluation = async () => {
    setRunning(true)
    setError('')

    try {
      const result = await api.runRagEvaluation(topK)
      const reports = await api.ragEvaluationReports()

      setIndex(reports)
      setSelected(reports.reports[0]?.id ?? '')
      setReport(result)
    } catch (reason) {
      setError(String(reason))
    } finally {
      setRunning(false)
    }
  }

  const summary = report?.summary

  return (
    <section className="rag-evaluation">
      <header className="rag-evaluation-header">
        <div>
          <h2>RAG Evaluation Engine</h2>
          <p>
            Multilingual retrieval quality and performance
          </p>
        </div>

        <button
          type="button"
          disabled={loading || running}
          onClick={() => {
            setError('')
            setLoading(true)
            setRevision(value => value + 1)
          }}
        >
          <RefreshCw size={16} />
          Refresh
        </button>
      </header>

      <div className="rag-evaluation-controls">
        <label>
          Top K
          <select
            value={topK}
            disabled={running}
            onChange={event =>
              setTopK(Number(event.target.value))
            }
          >
            {[1, 2, 3, 5, 10].map(value => (
              <option key={value} value={value}>
                Top {value}
              </option>
            ))}
          </select>
        </label>

        <button
          type="button"
          className="rag-run-button"
          disabled={running || loading}
          onClick={() => void runEvaluation()}
        >
          <Play size={16} />
          {running ? 'Evaluating...' : 'Run Evaluation'}
        </button>
      </div>

      {error && (
        <p className="rag-error" role="alert">
          {error}
        </p>
      )}

      {loading && <p>Loading reports...</p>}

      {index && index.reports.length > 0 && (
        <label className="rag-report-selector">
          Evaluation history
          <select
            value={selected}
            disabled={running}
            onChange={event => {
              setReport(null)
              setSelected(event.target.value)
            }}
          >
            {index.reports.map(item => (
              <option key={item.id} value={item.id}>
                {new Date(item.created_at).toLocaleString()}
                {' · Top '}{item.top_k}
              </option>
            ))}
          </select>
        </label>
      )}

      {index?.reports.length === 0 && !report && (
        <p>No evaluation reports available.</p>
      )}

      {summary && report && (
        <>
          <p>
            {summary.queries} benchmark queries
            {' · Top '}{report.top_k}
            {' · CPU Retrieval'}
          </p>

          <div className="rag-metrics-grid">
            <article className="rag-metric-card">
              <Target size={21} />
              <span>Precision</span>
              <strong>{percent(summary.precision)}</strong>
            </article>

            <article className="rag-metric-card">
              <Search size={21} />
              <span>Recall</span>
              <strong>{percent(summary.recall)}</strong>
            </article>

            <article className="rag-metric-card">
              <Activity size={21} />
              <span>MRR</span>
              <strong>{summary.mrr.toFixed(4)}</strong>
            </article>

            <article className="rag-metric-card">
              <Activity size={21} />
              <span>nDCG</span>
              <strong>{summary.ndcg.toFixed(4)}</strong>
            </article>

            <article className="rag-metric-card">
              <Target size={21} />
              <span>Hit Rate</span>
              <strong>{percent(summary.hit_rate)}</strong>
            </article>

            <article className="rag-metric-card">
              <Zap size={21} />
              <span>Average Latency</span>
              <strong>
                {summary.avg_latency_ms.toFixed(2)} ms
              </strong>
            </article>
          </div>

          <h3>Language Performance</h3>

          <div className="rag-language-grid">
            {Object.entries(report.languages).map(
              ([language, metrics]) => (
                <article
                  className="rag-language-card"
                  key={language}
                >
                  <h3>
                    {{
                      en: 'English',
                      ru: 'Russian',
                      uk: 'Ukrainian',
                    }[language] ?? language}
                  </h3>

                  <p>Queries: {metrics.queries}</p>
                  <p>Recall: {percent(metrics.recall)}</p>
                  <p>MRR: {metrics.mrr.toFixed(4)}</p>
                  <p>nDCG: {metrics.ndcg.toFixed(4)}</p>
                  <p>Hit Rate: {percent(metrics.hit_rate)}</p>

                  <div className="rag-progress">
                    <div
                      style={{
                        width: `${metrics.hit_rate * 100}%`,
                      }}
                    />
                  </div>
                </article>
              )
            )}
          </div>

          <h3>Benchmark Results</h3>

          <div className="rag-table-wrapper">
            <table className="rag-results-table">
              <thead>
                <tr>
                  <th>Query</th>
                  <th>Language</th>
                  <th>Expected</th>
                  <th>Retrieved</th>
                  <th>Hit</th>
                  <th>RR</th>
                  <th>Latency</th>
                </tr>
              </thead>

              <tbody>
                {report.results.map(result => (
                  <tr key={result.id}>
                    <td>{result.query}</td>
                    <td>{result.language.toUpperCase()}</td>
                    <td>{result.expected.join(', ')}</td>
                    <td>{result.retrieved.join(', ')}</td>
                    <td>
                      <span
                        className={
                          result.hit_rate
                            ? 'rag-hit'
                            : 'rag-miss'
                        }
                      >
                        {result.hit_rate ? 'PASS' : 'MISS'}
                      </span>
                    </td>
                    <td>
                      {result.reciprocal_rank.toFixed(2)}
                    </td>
                    <td>
                      {result.latency_ms.toFixed(2)} ms
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <p className="rag-evaluation-note">
            Retrieval metrics measure document relevance,
            not generated answer accuracy.
          </p>
        </>
      )}
    </section>
  )
}

export default RAGEvaluationDashboard