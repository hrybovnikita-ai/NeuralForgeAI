import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { NeuralForgeApi } from '../api'
import { EvaluationDashboard } from '../components/EvaluationDashboard'

const validation = { ready: false, dataset: { count: 801, duplicate_prompt_rows: 0, duplicate_template_rows: 20 }, checkpoints: { 'LoRA v2': { valid: false, errors: ['Checkpoint incomplete'] } } }
afterEach(cleanup)

describe('Evaluation dashboard', () => {
  it('shows validation and the empty state without launching inference', async () => {
    const api = new NeuralForgeApi()
    vi.spyOn(api, 'evaluationReports').mockResolvedValue({ reports: [], unreadable: [] })
    vi.spyOn(api, 'evaluationValidation').mockResolvedValue(validation)
    render(<EvaluationDashboard api={api} />)
    expect(await screen.findByText(/No evaluation reports yet/)).toBeInTheDocument()
    expect(screen.getByText('Checkpoint incomplete')).toBeInTheDocument()
    expect(screen.getByText(/801 test examples/)).toBeInTheDocument()
    expect(screen.getByText(/Training protection/)).toBeInTheDocument()
  })

  it('shows errors and supports retry', async () => {
    const api = new NeuralForgeApi()
    vi.spyOn(api, 'evaluationReports').mockRejectedValueOnce(new Error('API offline')).mockResolvedValue({ reports: [], unreadable: [] })
    vi.spyOn(api, 'evaluationValidation').mockResolvedValue(validation)
    render(<EvaluationDashboard api={api} />)
    expect(await screen.findByRole('alert')).toHaveTextContent('API offline')
    fireEvent.click(screen.getByRole('button', { name: 'Refresh reports' }))
    expect(await screen.findByText(/No evaluation reports yet/)).toBeInTheDocument()
  })

  it('renders completed model comparisons and unavailable metrics', async () => {
    const api = new NeuralForgeApi()
    vi.spyOn(api, 'evaluationReports').mockResolvedValue({ reports: [{ id: 'report', created_at: '2026-12-14T12:00:00Z', status: 'completed', model_count: 3 }], unreadable: [] })
    vi.spyOn(api, 'evaluationValidation').mockResolvedValue(validation)
    const metrics = { count: 801, accuracy: .5, token_accuracy: .7, loss: 1, perplexity: null, latency_mean_seconds: 2, latency_p95_seconds: 3, tokens_per_second: 10 }
    vi.spyOn(api, 'evaluationReport').mockResolvedValue({ id: 'report', created_at: '', status: 'completed', dataset: { count: 801, sha256: 'abc', duplicate_prompt_rows: 0, duplicate_template_rows: 0 }, generation: { seed: 42, max_new_tokens: 128, device: 'cpu' }, limitations: ['Heuristic only'], models: ['Qwen Base', 'LoRA v1', 'LoRA v2'].map(name => ({ name, metrics, languages: { en: metrics }, benchmarks: { metrics }, hallucination: { count: 3, heuristic_rate: 0 } })) })
    render(<EvaluationDashboard api={api} />)
    expect(await screen.findByRole('table')).toBeInTheDocument()
    expect(screen.getByRole('rowheader', { name: 'Qwen Base' })).toBeInTheDocument()
    expect(screen.getAllByText('—')).toHaveLength(3)
  })
})
