import type { CocoScore, Truth } from '../lib/coco'
import type { Target } from '../models'
import type { Pass } from './engine'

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

export type SpeedRequest = { kind: 'speed'; target: Target; imageUrl: string; warmup: number; runs: number }
export type AccuracyRequest = { kind: 'accuracy'; target: Target; images: { id: number; url: string }[]; truths: Truth[] }
export type WorkerRequest = SpeedRequest | AccuracyRequest

export type SpeedResult = { kind: 'speed'; timings: Timings; pass: Pass; gpu: GpuInfo | null }
export type AccuracyResult = { kind: 'accuracy'; score: CocoScore; images: number; gpu: GpuInfo | null }
export type WorkerResult = SpeedResult | AccuracyResult

export type WorkerResponse =
  | { type: 'progress'; done: number; total: number; stage: string }
  | { type: 'result'; result: WorkerResult }
  | { type: 'error'; message: string }

export type LiveRequest =
  | { type: 'open'; target: Target }
  | { type: 'frame'; id: number; frame: VideoFrame | ImageBitmap; width: number; height: number; cutoff: number }

export type LiveResponse =
  | { type: 'ready'; gpu: GpuInfo | null }
  | { type: 'result'; id: number; pass: Pass }
  | { type: 'error'; message: string }
