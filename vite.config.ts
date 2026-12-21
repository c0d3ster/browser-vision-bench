import { createReadStream } from 'node:fs'
import { mkdir, writeFile } from 'node:fs/promises'
import type { ServerResponse } from 'node:http'
import { resolve } from 'node:path'
import { type Connect, type Plugin, defineConfig } from 'vite'

// Multi-threaded WASM needs these two headers. WebGPU does not.
const headers = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
}

const MEDIAPIPE_FILES = /^\/mediapipe\/(vision_wasm_module_internal\.(?:js|wasm))$/
const RESULT_NAME = /^[a-z0-9-]{1,120}$/
const MAX_RESULT_BYTES = 10_000_000

const readBody = async (request: Connect.IncomingMessage): Promise<string> => {
  const chunks: Buffer[] = []
  let size = 0
  for await (const chunk of request) {
    size += chunk.length
    if (size > MAX_RESULT_BYTES) throw new Error('Too large')
    chunks.push(chunk)
  }
  return Buffer.concat(chunks).toString('utf8')
}

const saveResult = async (request: Connect.IncomingMessage, response: ServerResponse): Promise<void> => {
  const { name, json } = JSON.parse(await readBody(request))
  if (!RESULT_NAME.test(name) || typeof json !== 'string') throw new Error('Bad result')
  const folder = resolve(import.meta.dirname, 'results')
  await mkdir(folder, { recursive: true })
  await writeFile(resolve(folder, `${name}.json`), json)
  response.end('saved')
}

const localFiles = (): Plugin => {
  const handle: Connect.NextHandleFunction = (request, response, next) => {
    const path = (request.url ?? '').split('?')[0]
    const file = path.match(MEDIAPIPE_FILES)?.[1]
    if (file) {
      response.setHeader('Content-Type', file.endsWith('.js') ? 'text/javascript' : 'application/wasm')
      createReadStream(resolve(import.meta.dirname, 'node_modules/@mediapipe/tasks-vision/wasm', file)).pipe(response)
      return
    }
    // Only the page itself may write files, not another site open in the same browser.
    if (path !== '/save-result' || request.method !== 'POST' || request.headers['sec-fetch-site'] !== 'same-origin') return next()
    saveResult(request, response).catch(() => {
      response.statusCode = 400
      response.end('Could not save')
    })
  }
  return {
    name: 'local-files',
    configureServer: ({ middlewares }) => void middlewares.use(handle),
    configurePreviewServer: ({ middlewares }) => void middlewares.use(handle),
  }
}

// Vite needs a default export here.
export default defineConfig({
  plugins: [localFiles()],
  server: { headers, watch: { ignored: ['**/results/**', '**/.venv/**', '**/.cache/**'] } },
  preview: { headers },
  worker: { format: 'es' },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  build: { rollupOptions: { input: ['index.html', 'live.html', 'preview.html'] } },
})
