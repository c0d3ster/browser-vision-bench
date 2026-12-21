import type { Detection } from '../lib/decode'
import type { Mask } from '../lib/masks'
import type { Pixels } from '../lib/preprocess'
import type { Target } from '../models'
import { openMediaPipe } from './mediapipe'
import { openOnnx } from './onnx'

/** Decoded pixels follow Python's exact resize, for matching published scores. Video frames are resized by the browser, as an app would. */
export type Source = { pixels: Pixels } | { frame: VideoFrame | ImageBitmap; width: number; height: number }

export type DetectSettings = {
  /** Lowest score to return. Scoring needs the unsure ones too. */
  threshold: number
  /** Lowest score that counts as a person in the mask. */
  cutoff: number
}

export type Pass = {
  detections: Detection[]
  mask: Mask | null
  /** MediaPipe does its own resizing inside the model call, so it only reports `modelMs`. */
  preprocessMs: number
  modelMs: number
  decodeMs: number
  totalMs: number
}

export type Engine = { detect: (source: Source, settings: DetectSettings) => Promise<Pass>; close: () => Promise<void> }

export const openEngine = (target: Target): Promise<Engine> => (target.backend === 'mediapipe' ? openMediaPipe(target) : openOnnx(target))
