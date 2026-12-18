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

/** Resizes RGBA pixels to a square and normalizes them into RF-DETR's `1x3xSxS` input, the way `predict()` does. */
export const preprocess = ({ data, width, height }: Pixels, size: number): Float32Array => {
  const x = sampleAxis(width, size)
  const y = sampleAxis(height, size)
  const plane = size * size
  const out = new Float32Array(plane * 3)
  const scale = STD.map((std) => 1 / (255 * std))
  const shift = MEAN.map((mean, c) => mean / STD[c])
  for (let row = 0; row < size; row++) {
    const top = y.low[row] * width
    const bottom = y.high[row] * width
    const wy = y.weight[row]
    for (let col = 0; col < size; col++) {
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
      const at = row * size + col
      out[at] = (data[a] * wa + data[b] * wb + data[c] * wc + data[d] * wd) * scale[0] - shift[0]
      out[at + plane] = (data[a + 1] * wa + data[b + 1] * wb + data[c + 1] * wc + data[d + 1] * wd) * scale[1] - shift[1]
      out[at + plane * 2] = (data[a + 2] * wa + data[b + 2] * wb + data[c + 2] * wc + data[d + 2] * wd) * scale[2] - shift[2]
    }
  }
  return out
}
