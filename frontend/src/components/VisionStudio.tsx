import { useCallback, useEffect, useRef, useState } from 'react'
import type { PointerEvent } from 'react'
import {
  AlertCircle,
  Check,
  ChartNoAxesCombined,
  CircleHelp,
  Eraser,
  ImagePlus,
  LoaderCircle,
  RefreshCw,
  ScanEye,
  Sparkles,
  Upload,
} from 'lucide-react'
import { ApiError, NeuralForgeApi } from '../api'
import type {
  Cifar10EvaluationResponse,
  VisionPredictionResponse,
  VisionStatusResponse,
} from '../types'
import { ActionButton, PageHeader, Panel, StatusChip } from './ui'
import './VisionStudio.css'

const MAX_FILE_SIZE = 5 * 1024 * 1024
const CANVAS_SIZE = 280
const SUPPORTED_IMAGE_TYPES = ['image/png', 'image/jpeg']
const CIFAR10_CLASSES = [
  'airplane',
  'automobile',
  'bird',
  'cat',
  'deer',
  'dog',
  'frog',
  'horse',
  'ship',
  'truck',
]
type VisionTask = 'mnist' | 'cifar10' | 'transfer'

interface VisionStudioProps {
  initialTask?: VisionTask
  api: NeuralForgeApi
}

interface PredictionHistoryItem {
  id: number
  result: VisionPredictionResponse
  createdAt: Date
}

function errorMessage(error: unknown): string {
  return error instanceof ApiError || error instanceof Error
    ? error.message
    : 'An unexpected vision API error occurred.'
}

function probabilityFor(
  result: VisionPredictionResponse,
  label: string,
): number {
  const probability = result.probabilities[label]
  return Number.isFinite(probability) ? Math.max(0, probability) : 0
}

export function VisionStudio({ api, initialTask }: VisionStudioProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const previewUrlRef = useRef('')
  const drawingRef = useRef(false)
  const hasPaintedRef = useRef(false)
  const historyIdRef = useRef(0)
  const statusRequestIdRef = useRef(0)
  const [visionTask, setVisionTask] = useState<VisionTask>(initialTask ?? 'mnist')
  const [status, setStatus] = useState<VisionStatusResponse | null>(null)
  const [statusLoading, setStatusLoading] = useState(true)
  const [statusError, setStatusError] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [isDragging, setIsDragging] = useState(false)
  const [isDrawing, setIsDrawing] = useState(false)
  const [hasDrawing, setHasDrawing] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [prediction, setPrediction] =
    useState<VisionPredictionResponse | null>(null)
  const [history, setHistory] = useState<PredictionHistoryItem[]>([])
  const [evaluation, setEvaluation] =
    useState<Cifar10EvaluationResponse | null>(null)
  const [evaluationLoading, setEvaluationLoading] = useState(false)
  const [evaluationError, setEvaluationError] = useState('')

  const loadStatus = useCallback(async () => {
    const requestId = ++statusRequestIdRef.current
    try {
      const result =
        visionTask === 'mnist'
          ? await api.visionStatus()
          : visionTask === 'cifar10'
            ? await api.cifar10Status()
            : await api.transferStatus()
      if (requestId === statusRequestIdRef.current) {
        setStatus(result)
        setStatusError('')
      }
    } catch (requestError) {
      if (requestId === statusRequestIdRef.current) {
        setStatus(null)
        setStatusError(errorMessage(requestError))
      }
    } finally {
      if (requestId === statusRequestIdRef.current) {
        setStatusLoading(false)
      }
    }
  }, [api, visionTask])

  useEffect(() => {
    const timer = window.setTimeout(() => void loadStatus(), 0)
    return () => window.clearTimeout(timer)
  }, [loadStatus])

  const refreshStatus = () => {
    setStatusLoading(true)
    setStatusError('')
    void loadStatus()
  }

  const selectVisionTask = (task: VisionTask) => {
    if (task === visionTask) return
    statusRequestIdRef.current += 1
    setVisionTask(task)
    setStatus(null)
    setStatusLoading(true)
    setStatusError('')
    setPrediction(null)
    setEvaluation(null)
    setEvaluationError('')
    setError('')
  }

  useEffect(
    () => () => {
      if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
    },
    [],
  )

  const clearCanvas = () => {
    const canvas = canvasRef.current
    if (canvas) canvas.width = CANVAS_SIZE
    hasPaintedRef.current = false
    setHasDrawing(false)
    setIsDrawing(false)
    setPrediction(null)
    setError('')
  }

  const resetInput = () => {
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
    previewUrlRef.current = ''
    setPreviewUrl('')
    setFile(null)
    setPrediction(null)
    setError('')
    clearCanvas()
  }

  const handleFile = (selected: File | undefined) => {
    if (!selected) return
    if (!SUPPORTED_IMAGE_TYPES.includes(selected.type)) {
      setError('Choose a PNG or JPG image.')
      return
    }
    if (selected.size > MAX_FILE_SIZE) {
      setError('Images must be 5 MB or smaller.')
      return
    }
    clearCanvas()
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
    const url = URL.createObjectURL(selected)
    previewUrlRef.current = url
    setPreviewUrl(url)
    setFile(selected)
    hasPaintedRef.current = false
    setHasDrawing(false)
    setIsDrawing(false)
    setPrediction(null)
    setError('')
  }

  const canvasPoint = (event: PointerEvent<HTMLCanvasElement>) => {
    const canvas = event.currentTarget
    const bounds = canvas.getBoundingClientRect()
    return {
      x: (event.clientX - bounds.left) * (canvas.width / bounds.width),
      y: (event.clientY - bounds.top) * (canvas.height / bounds.height),
    }
  }

  const startDrawing = (event: PointerEvent<HTMLCanvasElement>) => {
    if (file) return
    const canvas = event.currentTarget
    const context = canvas.getContext('2d')
    if (!context) {
      setError('Drawing is not available in this browser.')
      return
    }
    if (!hasPaintedRef.current) {
      context.fillStyle = '#fff'
      context.fillRect(0, 0, canvas.width, canvas.height)
      hasPaintedRef.current = true
      setHasDrawing(true)
    }
    drawingRef.current = true
    canvas.setPointerCapture(event.pointerId)
    const point = canvasPoint(event)
    context.beginPath()
    context.moveTo(point.x, point.y)
    context.lineTo(point.x + 0.01, point.y + 0.01)
    context.lineWidth = 19
    context.lineCap = 'round'
    context.lineJoin = 'round'
    context.strokeStyle = '#111'
    setIsDrawing(true)
    setPrediction(null)
    setError('')
  }

  const draw = (event: PointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current) return
    const context = event.currentTarget.getContext('2d')
    if (!context) return
    const point = canvasPoint(event)
    context.lineTo(point.x, point.y)
    context.stroke()
  }

  const stopDrawing = () => {
    drawingRef.current = false
  }

  const runPrediction = async () => {
    setLoading(true)
    setError('')
    setPrediction(null)
    try {
      let image = file
      if (!image && hasPaintedRef.current && canvasRef.current) {
        const blob = await new Promise<Blob | null>((resolve) =>
          canvasRef.current?.toBlob(resolve, 'image/png'),
        )
        if (!blob) throw new Error('Could not export the drawing as an image.')
        image = new File([blob], 'canvas-drawing.png', { type: 'image/png' })
      }
      if (!image) throw new Error('Upload an image or draw a digit first.')

      const result =
        visionTask === 'mnist'
          ? await api.predictVision(image)
          : visionTask === 'cifar10'
            ? await api.predictCifar10(image)
            : await api.predictTransfer(image)
      setPrediction(result)
      const historyId = historyIdRef.current++
      setHistory((items) => [
        { id: historyId, result, createdAt: new Date() },
        ...items,
      ].slice(0, 8))
    } catch (requestError) {
      setError(errorMessage(requestError))
    } finally {
      setLoading(false)
    }
  }

  const runEvaluation = async () => {
    setEvaluationLoading(true)
    setEvaluationError('')
    try {
      setEvaluation(
        visionTask === 'cifar10'
          ? await api.cifar10Evaluation()
          : await api.transferEvaluation(),
      )
    } catch (requestError) {
      setEvaluation(null)
      setEvaluationError(errorMessage(requestError))
    } finally {
      setEvaluationLoading(false)
    }
  }

  const isClassificationTask = visionTask !== 'mnist'
  const modelUnavailable =
    status?.available === false
  const probabilityLabels =
    isClassificationTask
      ? status?.class_names ?? CIFAR10_CLASSES
      : Array.from({ length: 10 }, (_, digit) => String(digit))

  return (
    <div className="page-stack vision-studio">
      <PageHeader
        description={
          visionTask === 'mnist'
            ? 'Sketch or upload a handwritten digit and let your local CNN bring it into focus.'
            : `Upload an image and classify it with your local ${visionTask === 'transfer' ? 'MobileNetV3 transfer model' : 'ResNet-18 model'}.`
        }
        eyebrow={
          visionTask === 'mnist'
            ? 'COMPUTER VISION · MNIST'
            : `COMPUTER VISION · CIFAR-10 · ${visionTask === 'transfer' ? 'TRANSFER LEARNING' : 'RESNET-18'}`
        }
        title="Vision Studio"
        action={
          <div className="vision-header-actions">
            <div aria-label="Vision task" className="vision-task-switch" role="group">
              <button
                aria-pressed={visionTask === 'mnist'}
                className={visionTask === 'mnist' ? 'is-selected' : ''}
                onClick={() => selectVisionTask('mnist')}
                type="button"
              >
                MNIST digits
              </button>
              <button
                aria-pressed={visionTask === 'cifar10'}
                className={visionTask === 'cifar10' ? 'is-selected' : ''}
                onClick={() => selectVisionTask('cifar10')}
                type="button"
              >
                ResNet-18
              </button>
              <button
                aria-pressed={visionTask === 'transfer'}
                className={visionTask === 'transfer' ? 'is-selected' : ''}
                onClick={() => selectVisionTask('transfer')}
                type="button"
              >
                MobileNetV3
              </button>
            </div>
            <StatusChip
              tone={
                status?.status === 'online' && !modelUnavailable
                  ? 'success'
                  : statusError || modelUnavailable
                    ? 'warning'
                    : 'neutral'
              }
            >
              <span className={`vision-live-dot${status?.status === 'online' && !modelUnavailable ? ' is-online' : ''}`} />
              {statusLoading
                ? 'Checking model'
                : modelUnavailable
                  ? 'Checkpoint pending'
                  : status?.status ?? 'Unavailable'}
            </StatusChip>
          </div>
        }
      />

      <section className="vision-welcome">
        <div className="vision-welcome-orb" aria-hidden="true">
          <span>{visionTask === 'mnist' ? '7' : '10'}</span>
          <i />
        </div>
        <div className="vision-welcome-copy">
          <span className="vision-kicker"><Sparkles size={13} /> {visionTask === 'mnist' ? 'YOUR CANVAS, IN FOCUS' : 'LOCAL OBJECT RECOGNITION'}</span>
          <h3>{visionTask === 'mnist' ? 'Give your next idea a number.' : 'Bring an image into focus.'}</h3>
          <p>
            {visionTask === 'mnist'
              ? 'Draw a digit or bring your own image. Every prediction runs through your local NeuralForge vision model.'
              : `Classify everyday objects across ten CIFAR-10 classes with ${visionTask === 'transfer' ? 'MobileNetV3 transfer learning' : 'ResNet-18'}.`}
          </p>
        </div>
        <div className="vision-model-badge">
          <span>ACTIVE MODEL</span>
          <strong>{status?.model ?? (statusLoading ? 'Connecting…' : 'Vision model')}</strong>
          <small>
            {status
              ? `${status.framework} · ${status.device} · ${status.classes} classes`
              : visionTask === 'mnist'
                ? '10 digit classes'
                : '10 object classes'}
          </small>
        </div>
      </section>

      {statusError && (
        <div className="vision-alert" role="alert">
          <AlertCircle size={17} />
          <span>Vision model status unavailable: {statusError}</span>
          <button onClick={() => void refreshStatus()} type="button" aria-label="Retry model status">
            <RefreshCw size={15} /> Retry
          </button>
        </div>
      )}
      {modelUnavailable && (
        <div className="vision-alert vision-checkpoint-alert" role="status">
          <AlertCircle size={17} />
          <span>
            {visionTask === 'transfer' ? 'MobileNetV3 transfer learning' : 'CIFAR-10 ResNet-18'} is unavailable until its checkpoint has been saved.
          </span>
          <button onClick={refreshStatus} type="button">
            <RefreshCw size={15} /> Check again
          </button>
        </div>
      )}

      <div className="vision-workspace">
        <Panel
          className="vision-input-panel"
          description={
            visionTask === 'mnist'
              ? 'Draw with your pointer or drop in a PNG or JPG.'
              : 'Sketch an object or drop in a photo for CIFAR-10 classification.'
          }
          title="Your input"
          action={
            <span className="vision-step"><span>01</span> INPUT</span>
          }
        >
          <div
            className={`vision-dropzone${isDragging ? ' is-dragging' : ''}${file ? ' has-file' : ''}`}
            onDragEnter={(event) => {
              event.preventDefault()
              setIsDragging(true)
            }}
            onDragOver={(event) => event.preventDefault()}
            onDragLeave={(event) => {
              if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
                setIsDragging(false)
              }
            }}
            onDrop={(event) => {
              event.preventDefault()
              setIsDragging(false)
              handleFile(event.dataTransfer.files[0])
            }}
          >
            {file && previewUrl ? (
              <div className="vision-image-preview">
                <img alt={`Preview of ${file.name}`} src={previewUrl} />
                <div className="vision-image-caption">
                  <ImagePlus size={14} />
                  <span title={file.name}>{file.name}</span>
                  <button onClick={resetInput} type="button" aria-label="Remove uploaded image">×</button>
                </div>
              </div>
            ) : (
              <div className="vision-canvas-wrap">
                <canvas
                  aria-label={
                    visionTask === 'mnist'
                      ? 'Draw a digit here'
                      : 'Draw a CIFAR-10 object here'
                  }
                  className="vision-canvas"
                  height={CANVAS_SIZE}
                  onPointerCancel={stopDrawing}
                  onPointerDown={startDrawing}
                  onPointerMove={draw}
                  onPointerUp={stopDrawing}
                  ref={canvasRef}
                  width={CANVAS_SIZE}
                />
                {!isDrawing && !hasDrawing && (
                  <span className="vision-canvas-placeholder">
                    <span>✳</span>
                    {visionTask === 'mnist' ? 'Draw a digit here' : 'Sketch an object'}
                  </span>
                )}
              </div>
            )}
            <div className="vision-drop-hint">
              <Upload size={14} />
              <span>Drop an image here or</span>
              <button onClick={() => fileInputRef.current?.click()} type="button">
                browse files
              </button>
              <input
                accept="image/png,image/jpeg"
                aria-label={
                  visionTask === 'mnist' ? 'Upload digit image' : 'Upload CIFAR-10 image'
                }
                onChange={(event) => {
                  handleFile(event.currentTarget.files?.[0])
                  event.currentTarget.value = ''
                }}
                ref={fileInputRef}
                type="file"
              />
            </div>
          </div>
          <div className="vision-input-meta">
            <span><CircleHelp size={13} /> PNG or JPG · max 5 MB</span>
            <span>{status?.input_size.join(' × ') ?? '28 × 28'} model input</span>
          </div>
          {error && (
            <div className="vision-error" role="alert">
              <AlertCircle size={15} />
              <span>{error}</span>
            </div>
          )}
          <div className="vision-actions">
            <ActionButton
              disabled={
                loading ||
                statusLoading ||
                modelUnavailable ||
                (!file && !hasDrawing)
              }
              icon={loading ? LoaderCircle : ScanEye}
              onClick={() => void runPrediction()}
            >
              {loading
                ? 'Recognizing…'
                : visionTask === 'mnist'
                  ? 'Recognize digit'
                  : 'Classify image'}
            </ActionButton>
            <button
              className="vision-clear-button"
              disabled={loading || (!file && !hasDrawing)}
              onClick={file ? resetInput : clearCanvas}
              type="button"
            >
              <Eraser size={15} /> Clear
            </button>
          </div>
        </Panel>

        <Panel
          className="vision-result-panel"
          description={
            visionTask === 'mnist'
              ? "The model's top digit and confidence distribution."
              : "The model's top class and confidence distribution."
          }
          title="Recognition"
          action={<span className="vision-step"><span>02</span> RESULT</span>}
        >
          {prediction ? (
            <div aria-live="polite" className="vision-recognition">
              <div className="vision-prediction-card">
                <span className="vision-prediction-caption">
                  <Check size={13} />
                  {visionTask === 'mnist' ? 'RECOGNIZED DIGIT' : 'PREDICTED CLASS'}
                </span>
                <div
                  className={`vision-digit${isClassificationTask ? ' vision-class-label' : ''}`}
                >
                  {prediction.class_name ?? prediction.prediction}
                </div>
                <div className="vision-confidence-row">
                  <span>Confidence</span>
                  <strong>{(prediction.confidence * 100).toFixed(1)}%</strong>
                </div>
                <div
                  aria-label={`Confidence ${(prediction.confidence * 100).toFixed(1)} percent`}
                  className="vision-confidence-track"
                >
                  <span style={{ width: `${Math.min(100, Math.max(0, prediction.confidence * 100))}%` }} />
                </div>
              </div>
              <div className="vision-chart-heading">
                <div>
                  <strong>Class probabilities</strong>
                  <span>
                    {visionTask === 'mnist'
                      ? 'Likelihood across all digits'
                      : 'Likelihood across CIFAR-10 classes'}
                  </span>
                </div>
                <span>10 classes</span>
              </div>
              <div
                aria-label={`${visionTask === 'mnist' ? 'Digit' : 'CIFAR-10 class'} probability chart`}
                className="vision-probability-chart"
                role="img"
              >
                {probabilityLabels.map((label, index) => {
                  const probability = probabilityFor(prediction, label)
                  const isPredicted =
                    visionTask === 'mnist'
                      ? index === prediction.prediction
                      : label === prediction.class_name
                  return (
                    <div className="vision-probability-column" key={label}>
                      <div className="vision-bar-track">
                        <span
                          className={isPredicted ? 'is-predicted' : ''}
                          style={{ height: `${Math.min(100, probability * 100)}%` }}
                        />
                      </div>
                      <span
                        className={isPredicted ? 'is-predicted' : ''}
                        title={label}
                      >
                        {visionTask === 'mnist' ? label : label.slice(0, 3)}
                      </span>
                    </div>
                  )
                })}
              </div>
              <div className="vision-result-footnote">
                <span className="vision-live-dot is-online" />
                {prediction.model} · {prediction.filename ?? 'Canvas drawing'}
              </div>
            </div>
          ) : (
            <div className="vision-result-empty">
              <div className="vision-empty-icon"><ScanEye size={23} /></div>
              <strong>Ready when you are</strong>
              <span>Your prediction and class probabilities will appear here.</span>
              <div className="vision-empty-digits" aria-hidden="true">0 1 2 3 4 5 6 7 8 9</div>
            </div>
          )}
        </Panel>
      </div>

      {isClassificationTask && (
        <Panel
          className="vision-evaluation-panel"
          description={`Evaluate the saved ${visionTask === 'transfer' ? 'MobileNetV3 transfer' : 'ResNet-18'} checkpoint against the local CIFAR-10 test split.`}
          title={visionTask === 'transfer' ? 'MobileNetV3 evaluation' : 'CIFAR-10 evaluation'}
          action={
            <ActionButton
              disabled={evaluationLoading || modelUnavailable || statusLoading}
              icon={evaluationLoading ? LoaderCircle : ChartNoAxesCombined}
              onClick={() => void runEvaluation()}
              variant="secondary"
            >
              {evaluationLoading ? 'Evaluating…' : 'Run evaluation'}
            </ActionButton>
          }
        >
          {evaluationError && (
            <div className="vision-error" role="alert">
              <AlertCircle size={15} />
              <span>{evaluationError}</span>
            </div>
          )}
          {evaluation ? (
            <>
              <div className="vision-evaluation-summary">
                {[
                  ['Accuracy', evaluation.accuracy],
                  ['Precision', evaluation.precision],
                  ['Recall', evaluation.recall],
                  ['F1-score', evaluation.f1_score],
                ].map(([label, value]) => (
                  <div className="vision-evaluation-metric" key={String(label)}>
                    <span>{label}</span>
                    <strong>{(Number(value) * 100).toFixed(1)}%</strong>
                  </div>
                ))}
              </div>
              <div className="vision-confusion-heading">
                <strong>Confusion matrix</strong>
                <span>{evaluation.samples.toLocaleString()} test images · macro average</span>
              </div>
              <div className="vision-confusion-scroll">
                <table aria-label="CIFAR-10 confusion matrix">
                  <thead>
                    <tr>
                      <th scope="col">Actual ↓ / Predicted →</th>
                      {probabilityLabels.map((label) => (
                        <th key={label} scope="col" title={label}>{label.slice(0, 3)}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {evaluation.confusion_matrix.map((row, rowIndex) => (
                      <tr key={probabilityLabels[rowIndex]}>
                        <th scope="row" title={probabilityLabels[rowIndex]}>
                          {probabilityLabels[rowIndex]}
                        </th>
                        {row.map((count, columnIndex) => (
                          <td
                            className={rowIndex === columnIndex ? 'is-diagonal' : ''}
                            key={probabilityLabels[columnIndex]}
                          >
                            {count}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : !evaluationError ? (
            <div className="vision-history-empty">
              <ChartNoAxesCombined size={16} />
              <span>Run evaluation to view class metrics and the confusion matrix.</span>
            </div>
          ) : null}
        </Panel>
      )}

      <Panel
        className="vision-history-panel"
        description="Recent results from this session."
        title="Prediction history"
        action={<span className="vision-history-count">{history.length} / 8</span>}
      >
        {history.length ? (
          <div className="vision-history-list">
            {history.map(({ id, result, createdAt }) => (
              <div className="vision-history-item" key={id}>
                <span className="vision-history-digit">{result.prediction}</span>
                <div className="vision-history-copy">
                  <strong>
                    {result.class_name
                      ? `CIFAR-10 · ${result.class_name}`
                      : `Digit ${result.prediction}`}
                  </strong>
                  <span>{result.filename ?? 'Canvas drawing'} · {createdAt.toLocaleTimeString()}</span>
                </div>
                <span className="vision-history-confidence">{(result.confidence * 100).toFixed(1)}%</span>
                <Check className="vision-history-check" size={16} />
              </div>
            ))}
          </div>
        ) : (
          <div className="vision-history-empty">
            <ImagePlus size={16} />
            <span>Your completed recognitions will be saved here.</span>
          </div>
        )}
      </Panel>
    </div>
  )
}
