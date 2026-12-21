import { FilesetResolver, ImageSegmenter, ObjectDetector } from '@mediapipe/tasks-vision'
import { categoryNamed } from '../lib/categories'
import type { Detection } from '../lib/decode'
import { maskFromProbabilities } from '../lib/masks'
import { type Target, modelUrl } from '../models'
import type { Engine, Source } from './engine'

const WASM_FOLDER = '/mediapipe'
/** Selfie's landscape model. It returns a mask as big as the picture it gets, so it gets one this size. */
const SELFIE_SIZE = { width: 256, height: 144 }

const toImage = (source: Source): VideoFrame | ImageBitmap | ImageData => {
  if ('frame' in source) return source.frame
  const { data, width, height } = source.pixels
  return new ImageData(data as Uint8ClampedArray<ArrayBuffer>, width, height)
}

const openSelfie = async (wasm: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>>, canvas: OffscreenCanvas, url: string): Promise<Engine> => {
  const segmenter = await ImageSegmenter.createFromOptions(wasm, {
    baseOptions: { modelAssetPath: url, delegate: 'GPU' },
    canvas,
    runningMode: 'IMAGE',
    outputConfidenceMasks: true,
    outputCategoryMask: false,
  })
  const small = new OffscreenCanvas(SELFIE_SIZE.width, SELFIE_SIZE.height)
  const context = small.getContext('2d')
  if (!context) throw new Error('This browser cannot draw in a worker')
  return {
    detect: async (source, { cutoff }) => {
      const start = performance.now()
      // putImageData cannot scale, so still photos go through a bitmap first.
      const image = 'frame' in source ? source.frame : await createImageBitmap(toImage(source))
      context.drawImage(image, 0, 0, small.width, small.height)
      const prepared = performance.now()
      const result = segmenter.segment(small)
      const found = result.confidenceMasks?.[0]
      if (!found) throw new Error('Selfie returned no mask')
      // Reading the values waits for the GPU to finish, so it belongs to the model's time.
      const values = found.getAsFloat32Array()
      const ran = performance.now()
      const mask = maskFromProbabilities(values, found.width, found.height, cutoff)
      result.close()
      const end = performance.now()
      return { detections: [], mask, preprocessMs: prepared - start, modelMs: ran - prepared, decodeMs: end - ran, totalMs: end - start }
    },
    close: async () => segmenter.close(),
  }
}

const openDetector = async (wasm: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>>, canvas: OffscreenCanvas, url: string): Promise<Engine> => {
  const detector = await ObjectDetector.createFromOptions(wasm, {
    baseOptions: { modelAssetPath: url, delegate: 'GPU' },
    canvas,
    runningMode: 'IMAGE',
    scoreThreshold: 0.01,
    maxResults: 100,
  })
  return {
    detect: async (source, { threshold }) => {
      const start = performance.now()
      const result = detector.detect(toImage(source))
      const ran = performance.now()
      const detections = result.detections.flatMap(({ boundingBox, categories }): Detection[] => {
        const classId = categoryNamed(categories[0]?.categoryName ?? '')
        if (!boundingBox || !classId || categories[0].score < threshold) return []
        const { originX, originY, width, height } = boundingBox
        return [{ box: [originX, originY, originX + width, originY + height], score: categories[0].score, classId }]
      })
      const end = performance.now()
      return { detections, mask: null, preprocessMs: 0, modelMs: ran - start, decodeMs: end - ran, totalMs: end - start }
    },
    close: async () => detector.close(),
  }
}

export const openMediaPipe = async ({ model, precision }: Target): Promise<Engine> => {
  const wasm = await FilesetResolver.forVisionTasks(WASM_FOLDER, true)
  const canvas = new OffscreenCanvas(1, 1)
  const url = modelUrl(model.id, precision)
  return model.id === 'selfie' ? openSelfie(wasm, canvas, url) : openDetector(wasm, canvas, url)
}
