/// <reference lib="webworker" />
import { type Engine, openEngine } from './engine'
import { usedGpu, watchGpu } from './gpu'
import type { LiveRequest, LiveResponse } from './messages'

// Box scores need the unsure finds too.
const THRESHOLD = 0.01

let engine: Engine | null = null

const post = (message: LiveResponse): void => self.postMessage(message)

const handle = async (request: LiveRequest): Promise<void> => {
  if (request.type === 'open') {
    engine = await openEngine(request.target)
    return post({ type: 'ready', gpu: usedGpu() })
  }
  if (!engine) throw new Error('No model is open')
  const { id, frame, width, height, cutoff } = request
  try {
    post({ type: 'result', id, pass: await engine.detect({ frame, width, height }, { threshold: THRESHOLD, cutoff }) })
  } finally {
    frame.close()
  }
}

watchGpu()

self.onmessage = ({ data }: MessageEvent<LiveRequest>): void => {
  handle(data).catch((error: unknown) => post({ type: 'error', message: error instanceof Error ? error.message : String(error) }))
}
