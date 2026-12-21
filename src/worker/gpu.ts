import type { GpuInfo } from './messages'

let used: GpuInfo | null = null

/**
 * Records the GPU that the model's runtime really opens. Asking the browser for an adapter ourselves could name a
 * different one on a laptop with two GPUs, so this watches the runtime's own request instead.
 */
export const watchGpu = (): void => {
  watchWebGpu()
  watchWebGl()
}

const watchWebGpu = (): void => {
  if (typeof GPUAdapter === 'undefined') return
  const requestDevice = GPUAdapter.prototype.requestDevice
  GPUAdapter.prototype.requestDevice = function (this: GPUAdapter, descriptor?: GPUDeviceDescriptor): Promise<GPUDevice> {
    const { vendor, architecture, device, description, isFallbackAdapter } = this.info
    used = { vendor, architecture, device, description, isFallback: isFallbackAdapter, hasF16: this.features.has('shader-f16') }
    return requestDevice.call(this, descriptor)
  }
}

/** MediaPipe runs on WebGL. */
const watchWebGl = (): void => {
  const getContext = OffscreenCanvas.prototype.getContext as (this: OffscreenCanvas, ...args: unknown[]) => OffscreenRenderingContext | null
  OffscreenCanvas.prototype.getContext = function (this: OffscreenCanvas, ...args: unknown[]) {
    const context = getContext.apply(this, args)
    if (context instanceof WebGL2RenderingContext) used = describeWebGl(context)
    return context
  } as typeof OffscreenCanvas.prototype.getContext
}

export const describeWebGl = (gl: WebGL2RenderingContext): GpuInfo => {
  const details = gl.getExtension('WEBGL_debug_renderer_info')
  const description = String(gl.getParameter(details ? details.UNMASKED_RENDERER_WEBGL : gl.RENDERER))
  const vendor = ['nvidia', 'intel', 'apple', 'amd'].find((name) => description.toLowerCase().includes(name)) ?? ''
  return { vendor, architecture: '', device: '', description, isFallback: /swiftshader|llvmpipe/i.test(description), hasF16: false }
}

export const usedGpu = (): GpuInfo | null => used
