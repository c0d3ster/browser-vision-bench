import { afterEach, describe, expect, it, vi } from 'vitest'
import { Detector } from '../src/live/detector'
import { MODELS } from '../src/models'

/** A worker that never answers, like one that was just shut down. */
class SilentWorker {
  postMessage = vi.fn()
  terminate = vi.fn()
}

const frame = {} as VideoFrame

afterEach(() => vi.unstubAllGlobals())

describe('a closed model', () => {
  it('rejects the frame it was working on, and any sent later', async () => {
    vi.stubGlobal('Worker', SilentWorker)
    const detector = new Detector({ model: MODELS[0], precision: 'fp16', backend: 'webgpu' })
    const working = detector.detect(frame, 1, 1)
    detector.close()
    await expect(working).rejects.toThrow('Stopped')
    await expect(detector.detect(frame, 1, 1)).rejects.toThrow('Stopped')
  })
})
