import { DEFAULT_LIMITS, type Limits } from './lib/smooth'
import { element } from './ui'

const KEY = 'limits'

const isLimit = (value: unknown): value is number => typeof value === 'number' && value > 0

/** Shared by the video test and the live preview, and kept between visits. */
export const readLimits = (): Limits => {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? '{}')
    return {
      realTimeMs: isLimit(saved.realTimeMs) ? saved.realTimeMs : DEFAULT_LIMITS.realTimeMs,
      jumpMs: isLimit(saved.jumpMs) ? saved.jumpMs : DEFAULT_LIMITS.jumpMs,
    }
  } catch {
    return DEFAULT_LIMITS
  }
}

export const saveLimits = (limits: Limits): void => {
  try {
    localStorage.setItem(KEY, JSON.stringify(limits))
  } catch {
    // They still apply until the page closes.
  }
}

/** Connects the two number boxes, which have the same ids on both pages. Returns a way to set them from code. */
export const connectLimits = (onChange: (limits: Limits) => void): ((limits: Limits) => void) => {
  const realTime = element<HTMLInputElement>('real-time-ms')
  const jump = element<HTMLInputElement>('jump-ms')
  const show = ({ realTimeMs, jumpMs }: Limits): void => {
    realTime.value = String(realTimeMs)
    jump.value = String(jumpMs)
  }
  const apply = (limits: Limits): void => {
    saveLimits(limits)
    onChange(limits)
  }
  const onInput = (): void => {
    // A box being retyped is briefly empty. Waiting keeps the last good value.
    if (!isLimit(realTime.valueAsNumber) || !isLimit(jump.valueAsNumber)) return
    apply({ realTimeMs: realTime.valueAsNumber, jumpMs: jump.valueAsNumber })
  }
  ;[realTime, jump].forEach((input) => input.addEventListener('input', onInput))
  show(readLimits())
  return (limits) => {
    show(limits)
    apply(limits)
  }
}
