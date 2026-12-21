export type Detection = {
  /** Pixel corners: left, top, right, bottom. */
  box: [number, number, number, number]
  score: number
  /** COCO category id. The official checkpoints use the sparse ids directly. */
  classId: number
  /** Which of the model's outputs this came from, to look up its mask. */
  query?: number
}

type DecodeInput = {
  boxes: Float32Array
  logits: Float32Array
  width: number
  height: number
  threshold: number
}

/**
 * RF-DETR's decode: a sigmoid per class, then the best query/class pairs overall (as many as there are queries). One
 * query can give more than one class. Ties keep the lower query/class index, like the Python decoder.
 */
export const decode = ({ boxes, logits, width, height, threshold }: DecodeInput): Detection[] => {
  const queries = boxes.length / 4
  const classes = logits.length / queries
  // Comparing logits is the same as comparing scores, and skips a sigmoid for every pair that is dropped.
  const cutoff = Math.log(threshold / (1 - threshold))
  const kept: number[] = []
  for (let i = 0; i < logits.length; i++) if (logits[i] > cutoff) kept.push(i)
  kept.sort((a, b) => logits[b] - logits[a] || a - b)
  return kept.slice(0, queries).map((index) => {
    const query = Math.floor(index / classes)
    const at = query * 4
    const halfWidth = boxes[at + 2] / 2
    const halfHeight = boxes[at + 3] / 2
    const clampX = (value: number): number => Math.min(width, Math.max(0, value * width))
    const clampY = (value: number): number => Math.min(height, Math.max(0, value * height))
    return {
      box: [
        clampX(boxes[at] - halfWidth),
        clampY(boxes[at + 1] - halfHeight),
        clampX(boxes[at] + halfWidth),
        clampY(boxes[at + 1] + halfHeight),
      ],
      score: 1 / (1 + Math.exp(-logits[index])),
      classId: index % classes,
      query,
    }
  })
}
