import { useEffect, useState } from 'react'
import { FileText, MessageSquareText, Search, Trash2, UploadCloud } from 'lucide-react'
import type { NeuralForgeApi } from '../api'
import type { Citation, RagStatus } from '../types'
import { PageHeader, Panel } from './ui'
import './KnowledgeBase.css'

function errorText(error: unknown) {
  return error instanceof Error ? error.message : 'Knowledge Base request failed.'
}

export default function KnowledgeBase({ api, onChat }: {
  api: NeuralForgeApi
  onChat: (query: string) => void
}) {
  const [status, setStatus] = useState<RagStatus>()
  const [busy, setBusy] = useState('Opening index…')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [query, setQuery] = useState('')
  const [hits, setHits] = useState<Citation[]>()
  const [revision, setRevision] = useState(0)

  useEffect(() => {
    let current = true
    api.ragStatus().then(data => { if (current) setStatus(data) })
      .catch(err => { if (current) setError(errorText(err)) })
      .finally(() => { if (current) setBusy('') })
    return () => { current = false }
  }, [api, revision])

  async function run(label: string, task: () => Promise<void>) {
    setBusy(label)
    setError('')
    setNotice('')
    setHits(undefined)
    try {
      await task()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy('')
    }
  }

  function upload(file: File) {
    void run('Indexing ' + file.name + ' on CPU…', async () => {
      const result = await api.uploadKnowledge(file)
      setNotice(result.indexed ? file.name + ' added.' : 'This content is already indexed.')
      setStatus(await api.ragStatus())
    })
  }

  return <div className="page-stack kb">
    <PageHeader eyebrow="ADVANCED RAG V2" title="Knowledge Base"
      description="Search your documents across languages. Retrieval runs locally on CPU."
      action={<button className="forge-button" onClick={() => onChat(query.trim())}>
        <MessageSquareText size={16}/> Open local chat</button>} />
    <div className="kb-stats">
      <div><strong>{status?.documents ?? '—'}</strong> Sources</div>
      <div><strong>{status?.chunks ?? '—'}</strong> Passages</div>
      <div><strong>Hybrid</strong> BM25 + semantic search</div>
    </div>
    {error && <div className="inline-alert" role="alert">{error}
      <button className="forge-button" disabled={!!busy} onClick={() => {
        setError('')
        setBusy('Refreshing…')
        setRevision(v => v + 1)
      }}>Refresh index</button></div>}
    {(busy || notice) && <div role="status">{busy || notice}</div>}
    <div className="kb-columns">
      <Panel title="Source library" description={status?.embedding_model}>
        <label className="kb-upload">
          <UploadCloud size={25}/><strong>Choose a document</strong>
          <span>PDF, DOCX, TXT, MD or JSON · 10 MiB max</span>
          <input type="file" disabled={!!busy} accept=".pdf,.docx,.txt,.md,.json"
            onChange={event => {
              const file = event.target.files?.[0]
              event.target.value = ''
              if (file) upload(file)
            }}/>
        </label>
        <div className="kb-library">
          {status?.items.map(item => <div className="forge-row" key={item.id}>
            <FileText size={18}/>
            <div><strong>{item.source}</strong>
              <small>{item.chunks} passages · {item.characters.toLocaleString()} characters</small>
            </div>
            <button className="forge-button" disabled={!!busy} aria-label={'Remove ' + item.source}
              onClick={() => {
                if (!window.confirm('Remove ' + item.source + ' and its vectors? Saved chats keep their excerpts.')) return
                void run('Removing source…', async () => {
                  await api.removeKnowledge(item.id)
                  setStatus(await api.ragStatus())
                  setNotice('Source removed.')
                })
              }}><Trash2 size={15}/></button>
          </div>)}
          {status?.documents === 0 && <p>Your library is empty.</p>}
        </div>
      </Panel>
      <Panel title="Explore evidence" description="Preview the top five reranked passages without generating an answer.">
        <form onSubmit={event => {
          event.preventDefault()
          if (!busy && query.trim()) void run('Searching…', async () => {
            setHits((await api.searchKnowledge(query.trim())).sources)
          })
        }}>
          <input type="search" aria-label="Search documents" placeholder="Ask in any supported language"
            value={query} disabled={!!busy} maxLength={4000}
            onChange={e => { setQuery(e.target.value); setHits(undefined) }}/>
          <button className="forge-button" disabled={!!busy || !query.trim()}><Search size={15}/> Search</button>
        </form>
        {hits === undefined && <p>Enter a question to see ranked excerpts and their locations.</p>}
        {hits?.length === 0 && <p>No matching passages. Try another phrase.</p>}
        {hits?.map(hit => <article key={hit.id} className="forge-meter">
          <strong>[Source {hit.id}] {hit.source}</strong>
          <small>{hit.location} · Rank score {hit.score.toFixed(3)}</small>
          <p>{hit.text}</p>
        </article>)}
      </Panel>
    </div>
  </div>
}