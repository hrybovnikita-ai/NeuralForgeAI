import { useState } from 'react'
import { AlertCircle, Check, Database, FileUp, LoaderCircle } from 'lucide-react'
import Papa from 'papaparse'
import type {
  DataRecord,
  DatasetSummary,
  DatasetValidationResponse,
} from '../types'
import { NeuralForgeApi } from '../api'
import { ActionButton, EmptyState, PageHeader, Panel, StatusChip } from './ui'

interface ImportedDataset {
  name: string
  fields: string[]
  records: DataRecord[]
  target: string
}

interface DatasetManagerProps {
  api: NeuralForgeApi
  dataset: DatasetSummary | null
  onValidated: (dataset: DatasetSummary) => void
  onNavigateToTraining: () => void
}

export function DatasetManager({
  api,
  dataset,
  onValidated,
  onNavigateToTraining,
}: DatasetManagerProps) {
  const [imported, setImported] = useState<ImportedDataset | null>(null)
  const [validation, setValidation] = useState<DatasetValidationResponse | null>(
    null,
  )
  const [loadingFile, setLoadingFile] = useState(false)
  const [validating, setValidating] = useState(false)
  const [error, setError] = useState('')

  const importFile = (file: File | undefined) => {
    if (!file) return
    setError('')
    setValidation(null)
    setLoadingFile(true)
    Papa.parse<DataRecord>(file, {
      dynamicTyping: true,
      header: true,
      skipEmptyLines: 'greedy',
      complete: (result) => {
        setLoadingFile(false)
        if (result.errors.length) {
          setError(result.errors[0].message)
          return
        }
        const fields = result.meta.fields ?? []
        const records = result.data.map((record) =>
          Object.fromEntries(
            Object.entries(record).map(([key, value]) => [
              key,
              value === '' || value === undefined ? null : value,
            ]),
          ),
        ) as DataRecord[]
        if (!fields.length || !records.length) {
          setError('The CSV must include a header row and at least one data row.')
          return
        }
        setImported({
          name: file.name,
          fields,
          records,
          target: fields[fields.length - 1],
        })
      },
      error: (parseError) => {
        setLoadingFile(false)
        setError(parseError.message)
      },
    })
  }

  const validate = async () => {
    if (!imported) return
    setValidating(true)
    setError('')
    setValidation(null)
    try {
      const result = await api.validateDataset(imported.target, imported.records)
      setValidation(result)
      onValidated({
        name: imported.name,
        target: imported.target,
        records: imported.records,
        rows: result.rows,
        features: result.features,
        classes: result.classes,
      })
    } catch (validationError) {
      setError(
        validationError instanceof Error
          ? validationError.message
          : 'Dataset validation failed.',
      )
    } finally {
      setValidating(false)
    }
  }

  const previewFields = imported?.fields.slice(0, 6) ?? []

  return (
    <div className="page-stack">
      <PageHeader
        description="Import a CSV, select the prediction target, and validate it with the local engine."
        eyebrow="DATA WORKSPACE"
        title="Dataset manager"
        action={
          dataset ? (
            <StatusChip tone="success">
              <Check size={13} /> Dataset ready
            </StatusChip>
          ) : undefined
        }
      />

      <div className="two-column-layout dataset-layout">
        <Panel
          className="import-panel"
          description="CSV files are parsed in your browser and sent to the configured local API for validation."
          title="Import dataset"
        >
          <label className="upload-zone" htmlFor="dataset-file">
            <span className="upload-icon">
              {loadingFile ? (
                <LoaderCircle className="is-spinning" size={22} />
              ) : (
                <FileUp size={22} />
              )}
            </span>
            <strong>{imported ? imported.name : 'Choose a CSV file'}</strong>
            <span>Click to browse · CSV format</span>
            <input
              accept=".csv,text/csv"
              aria-label="Upload dataset CSV"
              id="dataset-file"
              onChange={(event) => importFile(event.currentTarget.files?.[0])}
              type="file"
            />
          </label>

          {imported && (
            <>
              <label className="field-label" htmlFor="target-column">
                Prediction target
              </label>
              <select
                id="target-column"
                onChange={(event) => {
                  setImported({ ...imported, target: event.currentTarget.value })
                  setValidation(null)
                }}
                value={imported.target}
              >
                {imported.fields.map((field) => (
                  <option key={field} value={field}>
                    {field}
                  </option>
                ))}
              </select>
              <div className="dataset-summary-row">
                <span>Rows detected</span>
                <strong>{imported.records.length.toLocaleString()}</strong>
                <span>Columns</span>
                <strong>{imported.fields.length}</strong>
              </div>
              <ActionButton
                disabled={validating || loadingFile}
                icon={validating ? LoaderCircle : Check}
                onClick={() => void validate()}
              >
                {validating ? 'Validating with API…' : 'Validate dataset'}
              </ActionButton>
            </>
          )}
          {error && <InlineError message={error} />}
          {validation && (
            <div className="success-message" role="status">
              <Check size={16} />
              <span>
                API validation passed · {validation.feature_count} features ·{' '}
                {validation.classes.length} classes
              </span>
            </div>
          )}
        </Panel>

        <Panel
          description={
            imported
              ? `Showing up to 5 rows from ${imported.name}`
              : 'Your dataset preview will appear here after importing a CSV.'
          }
          title="Preview"
        >
          {imported ? (
            <div className="table-scroll">
              <table className="data-table preview-table">
                <thead>
                  <tr>
                    {previewFields.map((field) => (
                      <th key={field}>{field}</th>
                    ))}
                    {imported.fields.length > previewFields.length && (
                      <th>More</th>
                    )}
                  </tr>
                </thead>
                <tbody>
                  {imported.records.slice(0, 5).map((record, rowIndex) => (
                    <tr key={`${imported.name}-${rowIndex}`}>
                      {previewFields.map((field) => (
                        <td key={field}>
                          {record[field] === null ? (
                            <span className="muted-value">null</span>
                          ) : (
                            String(record[field])
                          )}
                        </td>
                      ))}
                      {imported.fields.length > previewFields.length && (
                        <td className="muted-value">
                          +{imported.fields.length - previewFields.length}
                        </td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <EmptyState
              description="No sample records are displayed until you choose a file."
              icon={Database}
              title="No dataset loaded"
            />
          )}
        </Panel>
      </div>

      {dataset && (
        <Panel
          action={
            <ActionButton
              onClick={onNavigateToTraining}
              variant="secondary"
            >
              Configure training
            </ActionButton>
          }
          description="Validated by the configured FastAPI backend"
          title="Active dataset"
        >
          <div className="active-dataset-details">
            <div className="active-dataset-icon">
              <Database size={20} />
            </div>
            <div className="active-dataset-name">
              <strong>{dataset.name}</strong>
              <span>Target column: {dataset.target}</span>
            </div>
            <div className="dataset-detail">
              <span>Rows</span>
              <strong>{dataset.rows.toLocaleString()}</strong>
            </div>
            <div className="dataset-detail">
              <span>Features</span>
              <strong>{dataset.features.length}</strong>
            </div>
            <div className="dataset-detail">
              <span>Classes</span>
              <strong>{dataset.classes.length}</strong>
            </div>
          </div>
        </Panel>
      )}
    </div>
  )
}

function InlineError({ message }: { message: string }) {
  return (
    <div className="error-message" role="alert">
      <AlertCircle size={16} />
      <span>{message}</span>
    </div>
  )
}
