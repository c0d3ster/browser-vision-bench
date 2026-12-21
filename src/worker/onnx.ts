import * as ort from 'onnxruntime-web/webgpu'
import { PERSON } from '../lib/categories'
import { type Detection, decode } from '../lib/decode'
import { type Mask, maskFromGrids, maskFromPrototypes } from '../lib/masks'
import { type Pixels, type Placement, letterbox, preprocess, preprocessLetterboxed, stretch } from '../lib/preprocess'
import { decodeSparrow, decodeYolo } from '../lib/rows'
import { type Target, modelUrl } from '../models'
import type { DetectSettings, Engine, Source } from './engine'

const WASM_THREADS = 4

type Frame = { width: number; height: number }
type Found = { detections: Detection[]; mask: Mask | null }

const openSession = async ({ model, precision, backend }: Target): Promise<ort.InferenceSession> => {
  ort.env.logLevel = 'error'
  if (backend === 'wasm') ort.env.wasm.numThreads = self.crossOriginIsolated ? WASM_THREADS : 1
  const response = await fetch(modelUrl(model.id, precision))
  // The dev server answers a missing file with the page's HTML.
  if (!response.ok || response.headers.get('content-type')?.includes('text/html')) throw new Error('Model not found. Run: python scripts/setup.py')
  // Only one provider is named, so the runtime fails instead of quietly moving the whole model to the CPU.
  return ort.InferenceSession.create(await response.arrayBuffer(), { executionProviders: [backend] })
}

const floats = (tensor: ort.Tensor): Float32Array => tensor.data as Float32Array

const shapeOf = ({ dims }: ort.Tensor): [number, number, number] => [dims[1], dims[2], dims[3]]

const read = ({ model }: Target, outputs: ort.InferenceSession.ReturnType, place: Placement, frame: Frame, { threshold, cutoff }: DetectSettings): Found => {
  const { inputSize, output, family } = model
  const people = (detections: readonly Detection[]): Detection[] => detections.filter(({ classId, score }) => classId === PERSON && score >= cutoff)
  if (family === 'rfdetr') {
    const detections = decode({ boxes: floats(outputs.dets), logits: floats(outputs.labels), ...frame, threshold })
    if (output === 'boxes') return { detections, mask: null }
    const [, height, width] = shapeOf(outputs.masks)
    return { detections, mask: maskFromGrids(people(detections), floats(outputs.masks), width, height) }
  }
  if (family === 'yolo') {
    const rows = floats(outputs.output0)
    const columns = outputs.output0.dims[2]
    const detections = decodeYolo({ rows, columns, place, ...frame, threshold })
    if (output === 'boxes') return { detections, mask: null }
    const shape = shapeOf(outputs.output1)
    const mask = maskFromPrototypes({
      people: people(detections), coefficients: rows, offset: 6, stride: columns, prototypes: floats(outputs.output1), shape, place, inputSize, frame,
    })
    return { detections, mask }
  }
  const rows = floats(outputs.detections)
  if (output === 'boxes') return { detections: decodeSparrow({ rows, place, ...frame, threshold }).detections, mask: null }
  const shape = shapeOf(outputs.prototypes)
  const { detections, coefficients } = decodeSparrow({
    rows, place, ...frame, threshold, coefficients: floats(outputs.coefficients), coefficientCount: shape[0],
  })
  if (!coefficients) throw new Error('Sparrow returned no mask data')
  const mask = maskFromPrototypes({
    people: people(detections), coefficients, offset: 0, stride: shape[0], prototypes: floats(outputs.prototypes), shape, place, inputSize, frame,
  })
  return { detections, mask }
}

export const openOnnx = async (target: Target): Promise<Engine> => {
  const { family, inputSize } = target.model
  const session = await openSession(target)
  const isStretched = family === 'rfdetr'
  // Reading pixels back is what this canvas is for, so it stays in normal memory instead of on the GPU.
  const context = new OffscreenCanvas(inputSize, inputSize).getContext('2d', { willReadFrequently: true })
  if (!context) throw new Error('This browser cannot read image pixels in a worker')
  context.imageSmoothingQuality = 'medium'

  const toPixels = (source: Source, place: Placement): Pixels => {
    if ('pixels' in source) return source.pixels
    context.drawImage(source.frame, 0, 0, place.width, place.height)
    return context.getImageData(0, 0, place.width, place.height)
  }

  return {
    detect: async (source, settings) => {
      const start = performance.now()
      const { width, height } = 'pixels' in source ? source.pixels : source
      const place = isStretched ? stretch(inputSize) : letterbox(width, height, inputSize)
      const pixels = toPixels(source, place)
      const input = isStretched ? preprocess(pixels, inputSize) : preprocessLetterboxed(pixels, inputSize)
      const tensor = new ort.Tensor('float32', input, [1, 3, inputSize, inputSize])
      const prepared = performance.now()
      const outputs = await session.run({ [session.inputNames[0]]: tensor })
      const ran = performance.now()
      const found = read(target, outputs, place, { width, height }, settings)
      const end = performance.now()
      return { ...found, preprocessMs: prepared - start, modelMs: ran - prepared, decodeMs: end - ran, totalMs: end - start }
    },
    close: () => session.release(),
  }
}
