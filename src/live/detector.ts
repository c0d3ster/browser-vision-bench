import type { Target } from '../models'
import type { Pass } from '../worker/engine'
import type { GpuInfo, LiveRequest, LiveResponse } from '../worker/messages'

type Waiting = { resolve: (response: LiveResponse) => void; reject: (error: Error) => void }

/** One model in its own worker, so finding people never blocks drawing. Takes one frame at a time. */
export class Detector {
  gpu: GpuInfo | null = null
  private readonly worker = new Worker(new URL('../worker/live.worker.ts', import.meta.url), { type: 'module' })
  private waiting: Waiting | null = null
  private nextId = 0
  private isClosed = false

  constructor(private readonly target: Target) {
    this.worker.onmessage = ({ data }: MessageEvent<LiveResponse>): void => {
      if (data.type === 'error') return this.fail(new Error(data.message))
      this.waiting?.resolve(data)
    }
    this.worker.onerror = (event): void => this.fail(new Error(event.message || 'The model worker failed to load'))
  }

  open = async (): Promise<void> => {
    const response = await this.ask({ type: 'open', target: this.target })
    if (response.type === 'ready') this.gpu = response.gpu
  }

  /** Takes ownership of the frame and closes it. */
  detect = async (frame: VideoFrame | ImageBitmap, width: number, height: number, cutoff = this.target.model.cutoff): Promise<Pass> => {
    const response = await this.ask({ type: 'frame', id: this.nextId++, frame, width, height, cutoff }, [frame])
    if (response.type !== 'result') throw new Error('Unexpected answer from the model worker')
    return response.pass
  }

  close = (): void => {
    this.isClosed = true
    this.worker.terminate()
    this.fail(new DOMException('Stopped', 'AbortError'))
  }

  private ask = (request: LiveRequest, transfer: Transferable[] = []): Promise<LiveResponse> =>
    new Promise((resolve, reject) => {
      // A closed worker never answers, so waiting for it would hang.
      if (this.isClosed) return reject(new DOMException('Stopped', 'AbortError'))
      this.waiting = { resolve, reject }
      this.worker.postMessage(request, transfer)
    })

  private fail = (error: Error): void => {
    this.waiting?.reject(error)
    this.waiting = null
  }
}
