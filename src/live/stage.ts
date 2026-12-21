import { PERSON } from '../lib/categories'
import { type Mask, maskFromBoxes } from '../lib/masks'
import { createPacer } from '../lib/pace'
import type { Result } from '../lib/people'
import { describeWebGl } from '../worker/gpu'
import type { GpuInfo } from '../worker/messages'
import { LOAD_SHADER, LOAD_SIZE, VERTEX } from './load'

/** Plain shows only the model's answer. The other two put the GPU load's picture on the people or behind them. */
export type View = 'plain' | 'people' | 'background'

const BOX_THICKNESS = 4
const BOX_COLOR = [0.56, 0.48, 1, 1] as const
/** A load this slow is timed once, so the page does not freeze. */
const SLOW_LOAD_MS = 100
const WARMUP_FRAMES = 20
const TIMED_FRAMES = 40
/** How much of the load's picture covers people, so they still show through. */
export const PEOPLE_OPACITY = 0.5
const VIEW_INDEX: Record<View, number> = { plain: 0, people: 1, background: 2 }

/** Reads every texture in every view, so switching views does not change the work. */
const COMPOSITE = `#version 300 es
precision highp float;
in vec2 uv;
out vec4 color;
uniform sampler2D video;
uniform sampler2D mask;
uniform sampler2D load;
uniform bool hasMask;
uniform bool hasLoad;
uniform int view;
uniform float opacity;
void main() {
  vec2 at = vec2(uv.x, 1.0 - uv.y);
  vec3 base = texture(video, at).rgb;
  vec3 effect = texture(load, uv).rgb;
  float person = smoothstep(0.44, 0.56, texture(mask, at).r) * (hasMask ? 1.0 : 0.0);
  vec3 tint = vec3(0.56, 0.48, 1.0);
  bool isPlain = view == 0 || !hasLoad;
  float amount = isPlain ? person * 0.65 : (view == 1 ? person * opacity : 1.0 - person);
  color = vec4(mix(base, isPlain ? tint : effect, amount), 1.0);
}`

const compile = (gl: WebGL2RenderingContext, fragment: string): WebGLProgram => {
  const program = gl.createProgram()
  ;([[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, fragment]] as const).forEach(([type, source]) => {
    const shader = gl.createShader(type)
    if (!shader) throw new Error('WebGL could not start')
    gl.shaderSource(shader, source)
    gl.compileShader(shader)
    gl.attachShader(program, shader)
  })
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(`Shader failed: ${gl.getProgramInfoLog(program)}`)
  return program
}

const createTexture = (gl: WebGL2RenderingContext): WebGLTexture => {
  const texture = gl.createTexture()
  gl.bindTexture(gl.TEXTURE_2D, texture)
  ;[gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T].forEach((wrap) => gl.texParameteri(gl.TEXTURE_2D, wrap, gl.CLAMP_TO_EDGE))
  ;[gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER].forEach((filter) => gl.texParameteri(gl.TEXTURE_2D, filter, gl.LINEAR))
  return texture
}

/** Draws the video, the result and the GPU load on one canvas. */
export class Stage {
  readonly gpu: GpuInfo
  view: View = 'plain'
  /** How much of the load's picture covers people in the On people view, from 0 to 1. */
  opacity = PEOPLE_OPACITY
  /** How hard the GPU load works. 0 turns it off. */
  steps = 0
  /** The lowest score a box needs to be drawn. Outlines arrive with theirs already applied. */
  cutoff = 0
  private readonly gl: WebGL2RenderingContext
  private readonly composite: WebGLProgram
  private readonly loadProgram: WebGLProgram
  private readonly video: WebGLTexture
  private readonly mask: WebGLTexture
  private readonly loadTexture: WebGLTexture
  private readonly loadBuffer: WebGLFramebuffer
  private result: Result | null = null
  private isLoadDue = createPacer()

  constructor(private readonly canvas: HTMLCanvasElement) {
    const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, powerPreference: 'high-performance' })
    if (!gl) throw new Error('This browser has no WebGL 2')
    this.gl = gl
    this.gpu = describeWebGl(gl)
    this.composite = compile(gl, COMPOSITE)
    this.loadProgram = compile(gl, LOAD_SHADER)
    this.video = createTexture(gl)
    this.mask = createTexture(gl)
    this.loadTexture = createTexture(gl)
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, LOAD_SIZE.width, LOAD_SIZE.height)
    this.loadBuffer = gl.createFramebuffer()
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.loadBuffer)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.loadTexture, 0)
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
  }

  reset = (width: number, height: number, steps: number, cutoff: number): void => {
    this.canvas.width = width
    this.canvas.height = height
    this.result = null
    this.cutoff = cutoff
    this.steps = steps
    this.isLoadDue = createPacer()
    this.uploadMask({ data: new Uint8Array(1), width: 1, height: 1 })
  }

  /** GPU time for one frame of the load with nothing else running, in ms. */
  measureLoad = (steps: number): number => {
    const { gl } = this
    const pixel = new Uint8Array(4)
    const time = (frames: number): number => {
      const start = performance.now()
      for (let i = 0; i < frames; i++) {
        this.drawLoad(steps, i * 16)
        // Reading a pixel back waits until the GPU has finished. It has to be every frame: Apple GPUs never draw a
        // frame that the next one covers, so reading only the last made the load look 40 times cheaper.
        gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel)
      }
      return (performance.now() - start) / frames
    }
    const first = time(1)
    if (first > SLOW_LOAD_MS) return first
    time(WARMUP_FRAMES)
    return time(TIMED_FRAMES)
  }

  showFrame = (video: HTMLVideoElement | VideoFrame): void => {
    const { gl } = this
    gl.bindTexture(gl.TEXTURE_2D, this.video)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video)
  }

  showResult = (result: Result): void => {
    this.result = result
    if (result.mask) return this.uploadMask(result.mask)
    if (this.view !== 'plain') this.uploadMask(maskFromBoxes(this.people(result), this.canvas.width, this.canvas.height))
  }

  /** Returns whether the GPU load drew a new frame. */
  draw = (time: number): boolean => {
    const { gl, composite, canvas, steps, result, view } = this
    const drewLoad = steps > 0 && this.isLoadDue(time)
    if (drewLoad) this.drawLoad(steps, time)
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    gl.viewport(0, 0, canvas.width, canvas.height)
    gl.useProgram(composite)
    ;([['video', this.video], ['mask', this.mask], ['load', this.loadTexture]] as const).forEach(([name, texture], unit) => {
      gl.activeTexture(gl.TEXTURE0 + unit)
      gl.bindTexture(gl.TEXTURE_2D, texture)
      gl.uniform1i(gl.getUniformLocation(composite, name), unit)
    })
    gl.activeTexture(gl.TEXTURE0)
    const showsMask = Boolean(result?.mask) || (view !== 'plain' && result !== null)
    gl.uniform1i(gl.getUniformLocation(composite, 'hasMask'), showsMask ? 1 : 0)
    gl.uniform1i(gl.getUniformLocation(composite, 'hasLoad'), steps > 0 ? 1 : 0)
    gl.uniform1i(gl.getUniformLocation(composite, 'view'), VIEW_INDEX[view])
    gl.uniform1f(gl.getUniformLocation(composite, 'opacity'), this.opacity)
    gl.drawArrays(gl.TRIANGLES, 0, 3)
    if (result && !result.mask && view === 'plain') this.drawBoxes(result)
    return drewLoad
  }

  private people = ({ detections }: Result): Result['detections'] =>
    detections.filter(({ classId, score }) => classId === PERSON && score >= this.cutoff)

  private uploadMask = ({ data, width, height }: Mask): void => {
    const { gl } = this
    gl.bindTexture(gl.TEXTURE_2D, this.mask)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, width, height, 0, gl.RED, gl.UNSIGNED_BYTE, data)
  }

  private drawLoad = (steps: number, time: number): void => {
    const { gl, loadProgram } = this
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.loadBuffer)
    gl.viewport(0, 0, LOAD_SIZE.width, LOAD_SIZE.height)
    gl.useProgram(loadProgram)
    gl.uniform1f(gl.getUniformLocation(loadProgram, 'time'), time / 1000)
    gl.uniform1i(gl.getUniformLocation(loadProgram, 'steps'), steps)
    gl.drawArrays(gl.TRIANGLES, 0, 3)
  }

  private drawBoxes = (result: Result): void => {
    const { gl, canvas } = this
    gl.enable(gl.SCISSOR_TEST)
    gl.clearColor(...BOX_COLOR)
    const fill = (x: number, y: number, width: number, height: number): void => {
      gl.scissor(Math.round(x), Math.round(canvas.height - y - height), Math.max(0, Math.round(width)), Math.max(0, Math.round(height)))
      gl.clear(gl.COLOR_BUFFER_BIT)
    }
    this.people(result).forEach(({ box: [left, top, right, bottom] }) => {
      fill(left, top, right - left, BOX_THICKNESS)
      fill(left, bottom - BOX_THICKNESS, right - left, BOX_THICKNESS)
      fill(left, top, BOX_THICKNESS, bottom - top)
      fill(right - BOX_THICKNESS, top, BOX_THICKNESS, bottom - top)
    })
    gl.disable(gl.SCISSOR_TEST)
  }
}
