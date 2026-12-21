const MEAN = [0.485, 0.456, 0.406] as const
const STD = [0.229, 0.224, 0.225] as const

export type Pixels = { data: Uint8ClampedArray; width: number; height: number }

type Axis = { low: Int32Array; high: Int32Array; weight: Float32Array }

/** Half-pixel bilinear sample positions along one axis, without antialiasing (torchvision's `antialias=False`). */
const sampleAxis = (source: number, target: number): Axis => {
  const low = new Int32Array(target)
  const high = new Int32Array(target)
  const weight = new Float32Array(target)
  for (let i = 0; i < target; i++) {
    const position = Math.max(0, (i + 0.5) * (source / target) - 0.5)
    low[i] = Math.min(source - 1, Math.floor(position))
    high[i] = Math.min(source - 1, low[i] + 1)
    weight[i] = position - low[i]
  }
  return { low, high, weight }
}

/** How a frame sits inside a model's square input. Stretched models fill it, letterboxed ones leave bars. */
export type Placement = { left: number; top: number; width: number; height: number }

type Normalize = { scale: readonly number[]; shift: readonly number[] }

const IMAGENET: Normalize = { scale: STD.map((std) => 1 / (255 * std)), shift: MEAN.map((mean, c) => mean / STD[c]) }
const UNIT: Normalize = { scale: [1 / 255, 1 / 255, 1 / 255], shift: [0, 0, 0] }
/** The gray YOLO and Sparrow were trained with around letterboxed images. */
const BAR = 114 / 255

const resizeInto = (out: Float32Array, { data, width, height }: Pixels, size: number, place: Placement, { scale, shift }: Normalize): void => {
  const x = sampleAxis(width, place.width)
  const y = sampleAxis(height, place.height)
  const plane = size * size
  for (let row = 0; row < place.height; row++) {
    const top = y.low[row] * width
    const bottom = y.high[row] * width
    const wy = y.weight[row]
    for (let col = 0; col < place.width; col++) {
      const left = x.low[col]
      const right = x.high[col]
      const wx = x.weight[col]
      const a = (top + left) * 4
      const b = (top + right) * 4
      const c = (bottom + left) * 4
      const d = (bottom + right) * 4
      const wa = (1 - wx) * (1 - wy)
      const wb = wx * (1 - wy)
      const wc = (1 - wx) * wy
      const wd = wx * wy
      const at = (row + place.top) * size + col + place.left
      out[at] = (data[a] * wa + data[b] * wb + data[c] * wc + data[d] * wd) * scale[0] - shift[0]
      out[at + plane] = (data[a + 1] * wa + data[b + 1] * wb + data[c + 1] * wc + data[d + 1] * wd) * scale[1] - shift[1]
      out[at + plane * 2] = (data[a + 2] * wa + data[b + 2] * wb + data[c + 2] * wc + data[d + 2] * wd) * scale[2] - shift[2]
    }
  }
}

/** Resizes RGBA pixels to a square and normalizes them into RF-DETR's `1x3xSxS` input, the way `predict()` does. */
export const preprocess = (pixels: Pixels, size: number): Float32Array => {
  const out = new Float32Array(size * size * 3)
  resizeInto(out, pixels, size, stretch(size), IMAGENET)
  return out
}

export const stretch = (size: number): Placement => ({ left: 0, top: 0, width: size, height: size })

export const letterbox = (width: number, height: number, size: number): Placement => {
  const ratio = Math.min(size / width, size / height)
  const fitted = { width: Math.max(1, Math.round(width * ratio)), height: Math.max(1, Math.round(height * ratio)) }
  return { ...fitted, left: Math.floor((size - fitted.width) / 2), top: Math.floor((size - fitted.height) / 2) }
}

/** YOLO's and Sparrow's input: the frame keeps its shape, with gray bars. */
export const preprocessLetterboxed = (pixels: Pixels, size: number): Float32Array => {
  const out = new Float32Array(size * size * 3).fill(BAR)
  resizeInto(out, pixels, size, letterbox(pixels.width, pixels.height, size), UNIT)
  return out
}
