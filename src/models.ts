export type ModelId = 'nano' | 'small' | 'medium'
export type Precision = 'fp16' | 'fp32'
export type Backend = 'webgpu' | 'wasm'

export type Model = { id: ModelId; label: string; inputSize: number }

export const MODELS: readonly Model[] = [
  { id: 'nano', label: 'RF-DETR Nano', inputSize: 384 },
  { id: 'small', label: 'RF-DETR Small', inputSize: 512 },
  { id: 'medium', label: 'RF-DETR Medium', inputSize: 576 },
]

export const PRECISIONS: readonly Precision[] = ['fp16', 'fp32']

export const modelUrl = (id: ModelId, precision: Precision): string => `/models/${id}-${precision}.onnx`

export type Published = { ms: number; map: number }

/**
 * BarsamErshadi's numbers from https://github.com/roboflow/rf-detr/issues/1024 (2026-11-06): base M3 MacBook Air,
 * 8-core GPU, headless Chrome 157, onnxruntime-web 1.31.1, WebGPU.
 */
export const PUBLISHED: Record<ModelId, Record<Precision, Published>> = {
  nano: { fp16: { ms: 39, map: 52.03 }, fp32: { ms: 52, map: 52.12 } },
  small: { fp16: { ms: 67, map: 56.5 }, fp32: { ms: 93, map: 56.51 } },
  medium: { fp16: { ms: 85, map: 58.17 }, fp32: { ms: 120, map: 58.43 } },
}

/** How far accuracy may drift from the published number before the page calls it a mismatch, in mAP points. */
export const MAP_TOLERANCE = 0.3
