import { useMemo, useState } from 'react'
import { ArrowRight, BrainCircuit, Network } from 'lucide-react'
import type { ModelVersion } from '../types'
import { newestFirst } from '../modelUtils'
import { EmptyState, PageHeader, Panel, StatusChip } from './ui'

export function NetworkVisualization({ models }: { models: ModelVersion[] }) {
  const neuralModels = useMemo(
    () =>
      newestFirst(
        models.filter((model) => model.algorithm === 'neural_network'),
      ),
    [models],
  )
  const [selectedId, setSelectedId] = useState('')
  const model =
    neuralModels.find((item) => item.id === selectedId) ?? neuralModels[0]

  return (
    <div className="page-stack">
      <PageHeader
        description="Visualize the saved PyTorch network dimensions returned by the model registry."
        eyebrow="MODEL INSPECTION"
        title="Neural network"
        action={
          neuralModels.length > 0 && (
            <StatusChip tone="purple">
              {neuralModels.length} saved network
              {neuralModels.length === 1 ? '' : 's'}
            </StatusChip>
          )
        }
      />
      {neuralModels.length === 0 ? (
        <Panel title="Network visualization">
          <EmptyState
            description="The architecture view is populated from saved neural-network metadata. No synthetic network is shown."
            icon={Network}
            title="No neural network versions"
          />
        </Panel>
      ) : model?.architecture ? (
        <>
          <Panel
            action={
              <label className="compact-select">
                <span className="sr-only">Select neural network version</span>
                <select
                  aria-label="Select neural network version"
                  onChange={(event) => setSelectedId(event.currentTarget.value)}
                  value={model.id}
                >
                  {neuralModels.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.name} · v{item.version}
                    </option>
                  ))}
                </select>
              </label>
            }
            description={`${model.id} · ${new Date(model.created_at).toLocaleString()}`}
            title="Saved network architecture"
          >
            <div className="network-meta-row">
              <StatusChip tone="purple">PyTorch · Adam</StatusChip>
              <StatusChip tone="neutral">
                Loss: {model.architecture.loss_function}
              </StatusChip>
            </div>
            <div className="network-visual">
              <LayerColumn
                count={model.architecture.input_units}
                label="Input"
                sublabel="Encoded feature units"
                tone="purple"
              />
              <ArrowRight aria-hidden="true" className="network-arrow" size={22} />
              <LayerColumn
                count={model.architecture.hidden_units}
                label="Hidden"
                sublabel="Dense · ReLU"
                tone="lime"
              />
              <ArrowRight aria-hidden="true" className="network-arrow" size={22} />
              <LayerColumn
                count={model.architecture.output_units}
                label="Output"
                sublabel={`${model.classes.length} target classes`}
                tone="blue"
              />
            </div>
          </Panel>
          <Panel
            description="Feature and class names are read from this saved model version."
            title="Network signature"
          >
            <div className="two-column-layout">
              <SignatureList label="Input features" values={model.features} />
              <SignatureList label="Target classes" values={model.classes} />
            </div>
          </Panel>
        </>
      ) : (
        <Panel title="Network architecture">
          <EmptyState
            description="This model version does not contain architecture metadata. Train a new neural model to inspect its exact layer dimensions."
            icon={BrainCircuit}
            title="Architecture metadata unavailable"
          />
        </Panel>
      )}
    </div>
  )
}

function LayerColumn({
  count,
  label,
  sublabel,
  tone,
}: {
  count: number
  label: string
  sublabel: string
  tone: 'purple' | 'lime' | 'blue'
}) {
  const shown = Math.min(count, 9)
  return (
    <div className={`network-layer tone-${tone}`}>
      <div className="network-nodes" aria-label={`${count} ${label} units`}>
        {Array.from({ length: shown }, (_, index) => (
          <span
            aria-hidden="true"
            className="network-node"
            key={`${label}-${index}`}
            style={{ animationDelay: `${index * 0.08}s` }}
          />
        ))}
        {count > shown && (
          <span className="network-node-more">+{count - shown}</span>
        )}
      </div>
      <strong>{label}</strong>
      <span className="layer-count">{count.toLocaleString()} units</span>
      <small>{sublabel}</small>
    </div>
  )
}

function SignatureList({
  label,
  values,
}: {
  label: string
  values: string[]
}) {
  return (
    <div className="signature-list">
      <span>{label}</span>
      <div className="token-list">
        {values.map((value) => (
          <span className="code-token" key={value}>
            {value}
          </span>
        ))}
      </div>
    </div>
  )
}
