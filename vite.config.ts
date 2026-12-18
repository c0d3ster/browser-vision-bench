import { defineConfig } from 'vite'

// Multi-threaded WASM needs these two headers. WebGPU does not.
const headers = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
}

// Vite needs a default export here.
export default defineConfig({
  server: { headers },
  preview: { headers },
  worker: { format: 'es' },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
})
