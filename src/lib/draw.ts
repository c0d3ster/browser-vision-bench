import type { Mask } from './masks'

const TINT = [143, 123, 255] as const
const EDGE = 128
/** How quickly the tint fades at the edge, in mask steps either side. */
const SOFTNESS = 24

/** Tints the people in a 2D canvas. */
export const drawMask = (context: CanvasRenderingContext2D, { data, width, height }: Mask, targetWidth: number, targetHeight: number): void => {
  const image = new ImageData(width, height)
  data.forEach((value, i) => {
    const alpha = Math.max(0, Math.min(1, (value - EDGE + SOFTNESS) / (SOFTNESS * 2)))
    image.data.set([...TINT, alpha * 170], i * 4)
  })
  const small = new OffscreenCanvas(width, height)
  small.getContext('2d')?.putImageData(image, 0, 0)
  context.drawImage(small, 0, 0, targetWidth, targetHeight)
}
