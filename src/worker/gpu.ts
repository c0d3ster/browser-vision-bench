import type { GpuInfo } from './messages'

let used: GpuInfo | null = null

/**
 * Records the GPU that ONNX Runtime really opens. Asking the browser for an adapter ourselves could name a different
 * one on a laptop with two GPUs, so this watches the runtime's own request instead.
 */
export const watchGpu = (): void => {
  if (typeof GPUAdapter === 'undefined') return
  const requestDevice = GPUAdapter.prototype.requestDevice
  GPUAdapter.prototype.requestDevice = function (this: GPUAdapter, descriptor?: GPUDeviceDescriptor): Promise<GPUDevice> {
    const { vendor, architecture, device, description, isFallbackAdapter } = this.info
    used = { vendor, architecture, device, description, isFallback: isFallbackAdapter, hasF16: this.features.has('shader-f16') }
    return requestDevice.call(this, descriptor)
  }
}

export const usedGpu = (): GpuInfo | null => used
