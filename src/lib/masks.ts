import type { Detection } from './decode'
import type { Placement } from './preprocess'

/** One mask for everyone, stretched over the whole frame. 128 is the edge, 255 is certain. */
export type Mask = { data: Uint8Array; width: number; height: number }

const EDGE = 128
/** Scores past this many logits are certain either way. Keeping the slope around the edge lets it scale up smoothly. */
const LOGIT_RANGE = 8

const fromLogit = (logit: number): number => Math.max(0, Math.min(255, EDGE + (logit * 127) / LOGIT_RANGE))

/** RF-DETR gives each find its own small grid over the whole frame. */
export const maskFromGrids = (people: readonly Detection[], logits: Float32Array, width: number, height: number): Mask => {
  const size = width * height
  const data = new Uint8Array(size)
  people.forEach(({ query = 0 }) => {
    const from = query * size
    for (let i = 0; i < size; i++) {
      const value = fromLogit(logits[from + i])
      if (value > data[i]) data[i] = value
    }
  })
  return { data, width, height }
}

type PrototypeInput = {
  people: readonly Detection[]
  coefficients: Float32Array
  /** Where the first coefficient of a find sits, and how far apart finds are. */
  offset: number
  stride: number
  prototypes: Float32Array
  shape: readonly [count: number, height: number, width: number]
  place: Placement
  inputSize: number
  frame: { width: number; height: number }
}

/** YOLO and Sparrow mix shared prototype grids into one mask per find, cut off at its box. */
export const maskFromPrototypes = (input: PrototypeInput): Mask => {
  const { people, coefficients, offset, stride, prototypes, shape, place, inputSize, frame } = input
  const [count, gridHeight, gridWidth] = shape
  const perCell = inputSize / gridWidth
  // The letterbox bars are cut away here, so the mask lines up with the frame.
  const left = Math.round(place.left / perCell)
  const top = Math.round(place.top / perCell)
  const width = Math.min(gridWidth - left, Math.round(place.width / perCell))
  const height = Math.min(gridHeight - top, Math.round(place.height / perCell))
  const data = new Uint8Array(width * height)
  const plane = gridWidth * gridHeight
  people.forEach(({ query = 0, box }) => {
    const from = offset + query * stride
    const x0 = Math.max(0, Math.floor((box[0] / frame.width) * width))
    const x1 = Math.min(width, Math.ceil((box[2] / frame.width) * width))
    const y0 = Math.max(0, Math.floor((box[1] / frame.height) * height))
    const y1 = Math.min(height, Math.ceil((box[3] / frame.height) * height))
    const span = Math.max(0, x1 - x0)
    const line = new Float32Array(span)
    for (let y = y0; y < y1; y++) {
      line.fill(0)
      for (let c = 0; c < count; c++) {
        const weight = coefficients[from + c]
        const start = c * plane + (y + top) * gridWidth + x0 + left
        for (let x = 0; x < span; x++) line[x] += weight * prototypes[start + x]
      }
      for (let x = 0; x < span; x++) {
        const value = fromLogit(line[x])
        const at = y * width + x0 + x
        if (value > data[at]) data[at] = value
      }
    }
  })
  return { data, width, height }
}

/** Selfie gives one probability per pixel. The cutoff is moved to the edge value so every mask draws the same way. */
export const maskFromProbabilities = (values: Float32Array, width: number, height: number, cutoff: number): Mask => {
  const data = new Uint8Array(values.length)
  for (let i = 0; i < values.length; i++) {
    const p = values[i]
    data[i] = p < cutoff ? (p / cutoff) * (EDGE - 1) : EDGE + ((p - cutoff) / (1 - cutoff)) * 127
  }
  return { data, width, height }
}

const BOX_MASK_WIDTH = 320

/** Fills the boxes, so box models can also show an effect on people or behind them. */
export const maskFromBoxes = (people: readonly Detection[], frameWidth: number, frameHeight: number): Mask => {
  const width = BOX_MASK_WIDTH
  const height = Math.round((width * frameHeight) / frameWidth)
  const data = new Uint8Array(width * height)
  const scale = width / frameWidth
  people.forEach(({ box }) => {
    const [left, top, right, bottom] = box.map((value) => Math.round(value * scale))
    for (let y = Math.max(0, top); y < Math.min(height, bottom); y++) data.fill(255, y * width + Math.max(0, left), y * width + Math.min(width, right))
  })
  return { data, width, height }
}

/** Scales a mask to the size the correct answer is stored at, and cuts it at the edge. */
export const toGrid = ({ data, width, height }: Mask, gridWidth: number, gridHeight: number): Uint8Array => {
  const out = new Uint8Array(gridWidth * gridHeight)
  for (let row = 0; row < gridHeight; row++) {
    const y = Math.min(height - 1, Math.max(0, ((row + 0.5) * height) / gridHeight - 0.5))
    const y0 = Math.floor(y)
    const y1 = Math.min(height - 1, y0 + 1)
    const wy = y - y0
    for (let col = 0; col < gridWidth; col++) {
      const x = Math.min(width - 1, Math.max(0, ((col + 0.5) * width) / gridWidth - 0.5))
      const x0 = Math.floor(x)
      const x1 = Math.min(width - 1, x0 + 1)
      const wx = x - x0
      const upper = data[y0 * width + x0] * (1 - wx) + data[y0 * width + x1] * wx
      const lower = data[y1 * width + x0] * (1 - wx) + data[y1 * width + x1] * wx
      out[row * gridWidth + col] = upper * (1 - wy) + lower * wy >= EDGE ? 1 : 0
    }
  }
  return out
}

/** Calls back with every filled stretch of a run-length mask, as start and end positions. */
export const eachRun = (runs: readonly number[], visit: (start: number, end: number) => void): void => {
  let at = 0
  runs.forEach((length, i) => {
    if (i % 2 === 1) visit(at, at + length)
    at += length
  })
}

export const markedShare = ({ data }: Mask): number => data.reduce((count, value) => count + (value >= EDGE ? 1 : 0), 0) / data.length
