import type { CocoScore, Truth } from '../lib/coco'
import type { Detection } from '../lib/decode'
import type { Backend, Precision } from '../models'

export type GpuInfo = {
  vendor: string
  architecture: string
  device: string
  description: string
  /** True when the browser gave a software GPU, whose speed means nothing. */
  isFallback: boolean
  hasF16: boolean
}

export type Timings = { total: number[]; preprocess: number[]; model: number[]; decode: number[] }

export type Job = {
  modelUrl: string
  inputSize: number
  precision: Precision
  backend: Backend
}

export type SpeedRequest = Job & { kind: 'speed'; imageUrl: string; warmup: number; runs: number }
export type AccuracyRequest = Job & { kind: 'accuracy'; images: { id: number; url: string }[]; truths: Truth[] }
export type WorkerRequest = SpeedRequest | AccuracyRequest

export type SpeedResult = { kind: 'speed'; timings: Timings; detections: Detection[]; gpu: GpuInfo | null }
export type AccuracyResult = { kind: 'accuracy'; score: CocoScore; images: number; gpu: GpuInfo | null }
export type WorkerResult = SpeedResult | AccuracyResult

export type WorkerResponse =
  | { type: 'progress'; done: number; total: number; stage: string }
  | { type: 'result'; result: WorkerResult }
  | { type: 'error'; message: string }
