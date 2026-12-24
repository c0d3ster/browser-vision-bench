export type ModelId =
  | 'nano'
  | 'small'
  | 'medium'
  | 'yolo26n'
  | 'sparrow'
  | 'efficientdet'
  | 'seg-nano'
  | 'seg-small'
  | 'yolo26n-seg'
  | 'sparrow-seg'
  | 'selfie'
export type Family = 'rfdetr' | 'yolo' | 'sparrow' | 'mediapipe'
/**
 * `own` is MediaPipe's single file, which already picks its own precision. `int8` is RF-DETR's own INT8 export: 8-bit
 * weights and activations in its matrix multiplies, calibrated on 100 COCO images.
 */
export type Precision = 'fp16' | 'fp32' | 'int8' | 'own'
/** `mediapipe` is MediaPipe's own WebGL runtime. The other two are ONNX Runtime. */
export type Backend = 'webgpu' | 'wasm' | 'mediapipe'
export type Output = 'boxes' | 'outlines'

export type Model = {
  id: ModelId
  label: string
  family: Family
  output: Output
  inputSize: number
  license: string
  /** How sure the model must be before a person counts. Found on the practice clips, then locked. */
  cutoff: number
}

export type Target = { model: Model; precision: Precision; backend: Backend }

const APACHE = 'Apache 2.0'
const AGPL = 'AGPL-3.0 or paid'

export const MODELS: readonly Model[] = [
  { id: 'nano', label: 'RF-DETR Nano', family: 'rfdetr', output: 'boxes', inputSize: 384, license: APACHE, cutoff: 0.4 },
  { id: 'small', label: 'RF-DETR Small', family: 'rfdetr', output: 'boxes', inputSize: 512, license: APACHE, cutoff: 0.5 },
  { id: 'medium', label: 'RF-DETR Medium', family: 'rfdetr', output: 'boxes', inputSize: 576, license: APACHE, cutoff: 0.6 },
  { id: 'yolo26n', label: 'YOLO26n', family: 'yolo', output: 'boxes', inputSize: 640, license: AGPL, cutoff: 0.35 },
  { id: 'sparrow', label: 'Sparrow', family: 'sparrow', output: 'boxes', inputSize: 640, license: APACHE, cutoff: 0.55 },
  { id: 'efficientdet', label: 'MediaPipe Object Detector', family: 'mediapipe', output: 'boxes', inputSize: 320, license: APACHE, cutoff: 0.2 },
  // Set by hand. The practice clip picks a stricter one, which misses people in the dark on the close up clips.
  { id: 'seg-nano', label: 'RF-DETR Seg Nano', family: 'rfdetr', output: 'outlines', inputSize: 312, license: APACHE, cutoff: 0.3 },
  { id: 'seg-small', label: 'RF-DETR Seg Small', family: 'rfdetr', output: 'outlines', inputSize: 384, license: APACHE, cutoff: 0.65 },
  { id: 'yolo26n-seg', label: 'YOLO26n-seg', family: 'yolo', output: 'outlines', inputSize: 640, license: AGPL, cutoff: 0.15 },
  { id: 'sparrow-seg', label: 'Sparrow Seg', family: 'sparrow', output: 'outlines', inputSize: 640, license: APACHE, cutoff: 0.55 },
  { id: 'selfie', label: 'MediaPipe Selfie', family: 'mediapipe', output: 'outlines', inputSize: 256, license: APACHE, cutoff: 0.2 },
]

export const PRECISIONS: readonly Precision[] = ['fp16', 'fp32', 'int8']

export const modelUrl = (id: ModelId, precision: Precision): string =>
  precision === 'own' ? `/models/${id}.tflite` : `/models/${id}-${precision}.onnx`

/** Selfie marks pixels only, so it has no boxes to score on COCO. */
export const hasBoxes = ({ id }: Model): boolean => id !== 'selfie'

/** Only RF-DETR has its own INT8 export. */
export const hasPrecision = ({ family }: Model, precision: Precision): boolean => precision !== 'int8' || family === 'rfdetr'

/** Every way to run one model with the chosen settings. MediaPipe has only one. */
export const targetsFor = (model: Model, backend: 'webgpu' | 'wasm', precisions: readonly Precision[]): Target[] => {
  if (model.family === 'mediapipe') return backend === 'webgpu' ? [{ model, precision: 'own', backend: 'mediapipe' }] : []
  // FP16 gains nothing on the CPU, and the published CPU test used FP32 only. INT8 was made for the CPU, so it runs there too.
  return precisions
    .filter((precision) => hasPrecision(model, precision) && (backend === 'webgpu' || precision !== 'fp16'))
    .map((precision) => ({ model, precision, backend }))
}

/** False when setup.py has not made this model, for example YOLO26 without `--yolo`. */
export const isReady = async (target: Target): Promise<boolean> => (await downloadSize(target)) !== null

/** The model file's size in bytes, as a page would download it, or null when setup.py has not made it. */
export const downloadSize = async ({ model, precision }: Target): Promise<number | null> => {
  const response = await fetch(modelUrl(model.id, precision), { method: 'HEAD' })
  // The dev server answers a missing file with the page's HTML.
  if (!response.ok || response.headers.get('content-type')?.includes('text/html')) return null
  return Number(response.headers.get('content-length')) || 0
}

export const targetLabel = ({ model, precision, backend }: Target): string => {
  if (precision === 'own') return model.label
  return `${model.label}, ${precision.toUpperCase()}${backend === 'wasm' ? ', CPU' : ''}`
}

export type Published = { ms: number; map: number }

/**
 * BarsamErshadi's numbers from https://github.com/roboflow/rf-detr/issues/1024 (2026-11-06): base M3 MacBook Air,
 * 8-core GPU, headless Chrome 157, onnxruntime-web 1.31.1, WebGPU.
 */
export const PUBLISHED: Partial<Record<ModelId, Partial<Record<Precision, Published>>>> = {
  nano: { fp16: { ms: 39, map: 52.03 }, fp32: { ms: 52, map: 52.12 } },
  small: { fp16: { ms: 67, map: 56.5 }, fp32: { ms: 93, map: 56.51 } },
  medium: { fp16: { ms: 85, map: 58.17 }, fp32: { ms: 120, map: 58.43 } },
}

/** How far accuracy may drift from the published number before the page calls it a mismatch, in mAP points. */
export const MAP_TOLERANCE = 0.3
