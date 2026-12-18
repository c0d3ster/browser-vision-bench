/// <reference lib="webworker" />
import * as ort from 'onnxruntime-web/webgpu'
import { type ImageDetections, scoreCoco } from '../lib/coco'
import { type Detection, decode } from '../lib/decode'
import { type Pixels, preprocess } from '../lib/preprocess'
import { usedGpu, watchGpu } from './gpu'
import type { AccuracyRequest, AccuracyResult, Job, SpeedRequest, SpeedResult, Timings, WorkerRequest, WorkerResponse } from './messages'

const PREVIEW_THRESHOLD = 0.5
// Keeps the whole precision-recall curve, like RF-DETR's own COCO scoring.
const COCO_THRESHOLD = 0.001
const WASM_THREADS = 4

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

const openSession = async ({ modelUrl, backend }: Job): Promise<ort.InferenceSession> => {
  ort.env.logLevel = 'error'
  if (backend === 'wasm') ort.env.wasm.numThreads = self.crossOriginIsolated ? WASM_THREADS : 1
  const response = await fetch(modelUrl)
  // The dev server answers a missing file with the page's HTML.
  if (!response.ok || response.headers.get('content-type')?.includes('text/html')) {
    throw new Error(`Model not found: ${modelUrl}. Run: python scripts/setup.py`)
  }
  // Only one provider is named, so the runtime fails instead of quietly moving the whole model to the CPU.
  return ort.InferenceSession.create(await response.arrayBuffer(), { executionProviders: [backend] })
}

type Pass = { detections: Detection[]; preprocessMs: number; modelMs: number; decodeMs: number; totalMs: number }

/** One full pass, timed from decoded pixels to finished boxes. */
const detect = async (session: ort.InferenceSession, pixels: Pixels, inputSize: number, threshold: number): Promise<Pass> => {
  const start = performance.now()
  const input = new ort.Tensor('float32', preprocess(pixels, inputSize), [1, 3, inputSize, inputSize])
  const prepared = performance.now()
  const { dets, labels } = await session.run({ input })
  const ran = performance.now()
  const detections = decode({
    boxes: dets.data as Float32Array,
    logits: labels.data as Float32Array,
    width: pixels.width,
    height: pixels.height,
    threshold,
  })
  const end = performance.now()
  return { detections, preprocessMs: prepared - start, modelMs: ran - prepared, decodeMs: end - ran, totalMs: end - start }
}

const runSpeed = async (request: SpeedRequest): Promise<SpeedResult> => {
  const [pixels, session] = await Promise.all([loadPixels(request.imageUrl), openSession(request)])
  const { warmup, runs, inputSize } = request
  const timings: Timings = { total: [], preprocess: [], model: [], decode: [] }
  let detections: Detection[] = []
  for (let i = 0; i < warmup + runs; i++) {
    const pass = await detect(session, pixels, inputSize, PREVIEW_THRESHOLD)
    detections = pass.detections
    if (i >= warmup) {
      timings.total.push(pass.totalMs)
      timings.preprocess.push(pass.preprocessMs)
      timings.model.push(pass.modelMs)
      timings.decode.push(pass.decodeMs)
    }
    if (i % 10 === 9) post({ type: 'progress', done: i + 1, total: warmup + runs, stage: i < warmup ? 'warming up' : 'timing' })
  }
  await session.release()
  return { kind: 'speed', timings, detections, gpu: usedGpu() }
}

const runAccuracy = async (request: AccuracyRequest): Promise<AccuracyResult> => {
  const session = await openSession(request)
  const results: ImageDetections[] = []
  for (const { id, url } of request.images) {
    const { detections } = await detect(session, await loadPixels(url), request.inputSize, COCO_THRESHOLD)
    results.push({ imageId: id, detections })
    if (results.length % 10 === 0) post({ type: 'progress', done: results.length, total: request.images.length, stage: 'scoring' })
  }
  await session.release()
  return { kind: 'accuracy', score: scoreCoco(results, request.truths), images: results.length, gpu: usedGpu() }
}

watchGpu()

self.onmessage = async ({ data }: MessageEvent<WorkerRequest>): Promise<void> => {
  try {
    post({ type: 'result', result: data.kind === 'speed' ? await runSpeed(data) : await runAccuracy(data) })
  } catch (error) {
    post({ type: 'error', message: error instanceof Error ? error.message : String(error) })
  }
}
