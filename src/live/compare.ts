import { PERSON } from '../lib/categories'
import { drawMask } from '../lib/draw'
import { targetLabel } from '../models'
import { element } from '../ui'
import type { Recording } from './suite'

const LETTERS = 'ABCDEFGHIJ'
const WIDTH = 640

const shuffle = <T>(items: readonly T[]): T[] => {
  const mixed = [...items]
  for (let i = mixed.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1))
    ;[mixed[i], mixed[j]] = [mixed[j], mixed[i]]
  }
  return mixed
}

const draw = (context: CanvasRenderingContext2D, { footage, playback, start, target }: Recording): void => {
  const { video } = footage
  const { width, height } = context.canvas
  context.drawImage(video, 0, 0, width, height)
  // The same result that was on screen at this point of the real run, so lag shows up here too.
  const result = playback.shown.findLast(({ at }) => at <= start + video.currentTime * 1000)?.result
  if (!result) return
  if (result.mask) return drawMask(context, result.mask, width, height)
  context.strokeStyle = '#8f7bff'
  context.lineWidth = 3
  const scale = width / video.videoWidth
  result.detections.forEach(({ box: [left, top, right, bottom], classId, score }) => {
    if (classId !== PERSON || score < target.model.cutoff) return
    context.strokeRect(left * scale, top * scale, (right - left) * scale, (bottom - top) * scale)
  })
}

const groupKey = ({ footage, target, load }: Recording): string => `${target.model.output}/${load}/${footage.id}`

const groupName = ({ footage, target, load }: Recording): string =>
  `${target.model.output === 'boxes' ? 'Boxes' : 'Outlines'}, ${footage.label}${load === 'off' ? '' : `, GPU load ${load}`}`

/** Replays the last run's results next to each other with the names hidden. */
export class Comparison {
  private readonly section = element('compare')
  private readonly grid = element('compare-grid')
  private readonly select = element<HTMLSelectElement>('compare-clip')
  private readonly note = element('compare-note')
  private recordings: readonly Recording[] = []
  private animation = 0

  constructor(private readonly onPick: (clip: string, winner: string) => void) {
    this.select.addEventListener('change', () => this.show())
    element('compare-restart').addEventListener('click', () => this.show())
  }

  load = (recordings: readonly Recording[]): void => {
    this.stop()
    this.recordings = recordings
    const groups = new Map<string, Recording[]>()
    recordings.forEach((recording) => groups.set(groupKey(recording), [...(groups.get(groupKey(recording)) ?? []), recording]))
    const comparable = [...groups].filter(([, items]) => items.length > 1)
    this.section.hidden = !comparable.length
    this.select.replaceChildren(...comparable.map(([key, [first]]) => new Option(groupName(first), key)))
    this.grid.replaceChildren()
  }

  stop = (): void => {
    cancelAnimationFrame(this.animation)
    this.recordings.forEach(({ footage }) => footage.video.pause())
  }

  private show = (): void => {
    this.stop()
    const items = shuffle(this.recordings.filter((recording) => groupKey(recording) === this.select.value))
    if (!items.length) return
    const { video, isCamera } = { video: items[0].footage.video, isCamera: items[0].footage.video.srcObject !== null }
    if (isCamera) {
      this.note.textContent = 'Camera runs cannot be replayed. Record a video and choose "My video" instead.'
      return
    }
    this.note.textContent = 'Pick the one that looks best. The names appear after you choose.'
    const contexts = items.map((recording, i) => this.addChoice(recording, LETTERS[i], items))
    video.currentTime = 0
    video.loop = true
    void video.play()
    const tick = (): void => {
      contexts.forEach((context, i) => draw(context, items[i]))
      this.animation = requestAnimationFrame(tick)
    }
    tick()
  }

  private addChoice = (recording: Recording, letter: string, items: readonly Recording[]): CanvasRenderingContext2D => {
    if (letter === LETTERS[0]) this.grid.replaceChildren()
    const { videoWidth, videoHeight } = recording.footage.video
    const figure = document.createElement('figure')
    const canvas = Object.assign(document.createElement('canvas'), { width: WIDTH, height: Math.round((WIDTH * videoHeight) / videoWidth) })
    const button = Object.assign(document.createElement('button'), { type: 'button', textContent: `${letter} looks best` })
    button.addEventListener('click', () => {
      this.grid.querySelectorAll('button').forEach((other, i) => {
        other.disabled = true
        other.textContent = `${LETTERS[i]}: ${targetLabel(items[i].target)}`
      })
      figure.classList.add('picked')
      this.note.textContent = `You picked ${targetLabel(recording.target)}.`
      this.onPick(groupName(recording), targetLabel(recording.target))
    })
    figure.append(canvas, button)
    this.grid.append(figure)
    const context = canvas.getContext('2d')
    if (!context) throw new Error('This browser cannot draw')
    return context
  }
}
