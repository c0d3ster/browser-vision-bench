/// <reference lib="webworker" />
import { type ImageDetections, scoreCoco } from '../lib/coco'
import type { Pixels } from '../lib/preprocess'
import { type Pass, openEngine } from './engine'
import { usedGpu, watchGpu } from './gpu'
import type { AccuracyRequest, AccuracyResult, SpeedRequest, SpeedResult, Timings, WorkerRequest, WorkerResponse } from './messages'

const PREVIEW_THRESHOLD = 0.5
// Keeps the whole precision-recall curve, like RF-DETR's own COCO scoring.
const COCO_THRESHOLD = 0.001

const post = (message: WorkerResponse): void => self.postMessage(message)

const loadPixels = async (url: string): Promise<Pixels> => {
  const response = await fetch(url)
  if (!response.ok || !response.headers.get('content-type')?.startsWith('image/')) throw new Error(`Image not found: ${url}`)
  const bitmap = await createImageBitmap(await response.blob(), { colorSpaceConversion: 'none' })
  const { width, height } = bitmap
  const context = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true })
  if (!context) throw new Error('This browser cannot read image pixels in a worker')
  context.drawImage(bitmap, 0, 0)
  bitmap.close()
  return { data: context.getImageData(0, 0, width, height).data, width, height }
}

/** Times full passes, from decoded pixels to finished boxes or outlines. */
const runSpeed = async ({ target, imageUrl, warmup, runs }: SpeedRequest): Promise<SpeedResult> => {
  const [pixels, engine] = await Promise.all([loadPixels(imageUrl), openEngine(target)])
  const timings: Timings = { total: [], preprocess: [], model: [], decode: [] }
  const settings = { threshold: PREVIEW_THRESHOLD, cutoff: target.model.cutoff }
  let last: Pass | null = null
  for (let i = 0; i < warmup + runs; i++) {
    const pass = await engine.detect({ pixels }, settings)
    last = pass
    if (i >= warmup) {
      timings.total.push(pass.totalMs)
      timings.preprocess.push(pass.preprocessMs)
      timings.model.push(pass.modelMs)
      timings.decode.push(pass.decodeMs)
    }
    if (i % 10 === 9) post({ type: 'progress', done: i + 1, total: warmup + runs, stage: i < warmup ? 'warming up' : 'timing' })
  }
  await engine.close()
  if (!last) throw new Error('Nothing was timed')
  return { kind: 'speed', timings, pass: last, gpu: usedGpu() }
}

const runAccuracy = async ({ target, images, truths }: AccuracyRequest): Promise<AccuracyResult> => {
  const engine = await openEngine(target)
  const results: ImageDetections[] = []
  for (const { id, url } of images) {
    // Nothing can be this sure, so no time goes into outlines that this score does not use.
    const { detections } = await engine.detect({ pixels: await loadPixels(url) }, { threshold: COCO_THRESHOLD, cutoff: 2 })
    results.push({ imageId: id, detections })
    if (results.length % 10 === 0) post({ type: 'progress', done: results.length, total: images.length, stage: 'scoring' })
  }
  await engine.close()
  return { kind: 'accuracy', score: scoreCoco(results, truths), images: results.length, gpu: usedGpu() }
}

watchGpu()

self.onmessage = async ({ data }: MessageEvent<WorkerRequest>): Promise<void> => {
  try {
    post({ type: 'result', result: data.kind === 'speed' ? await runSpeed(data) : await runAccuracy(data) })
  } catch (error) {
    post({ type: 'error', message: error instanceof Error ? error.message : String(error) })
  }
}
