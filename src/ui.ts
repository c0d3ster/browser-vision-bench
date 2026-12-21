import { gpuName } from './report'
import type { GpuInfo } from './worker/messages'

const MACHINE_KEY = 'machine'

export const element = <T extends HTMLElement>(id: string): T => {
  const found = document.getElementById(id)
  if (!found) throw new Error(`Missing #${id}`)
  return found as T
}

export const addChoice = (parent: HTMLElement, value: string, label: string, checked = true): void => {
  const wrapper = document.createElement('label')
  const input = Object.assign(document.createElement('input'), { type: 'checkbox', value, checked })
  wrapper.append(input, ` ${label}`)
  parent.append(wrapper)
}

export const chosen = (parent: HTMLElement): string[] =>
  [...parent.querySelectorAll<HTMLInputElement>('input:checked')].map(({ value }) => value)

export const cell = (content: string, className = ''): HTMLTableCellElement =>
  Object.assign(document.createElement('td'), { textContent: content, className })

export const warn = (message: string): void => {
  const warning = element('warning')
  warning.textContent = message
  warning.hidden = !message
}

/** Names the GPU that ran and warns when its speeds cannot be trusted. */
export const showGpu = (gpu: GpuInfo): void => {
  element('gpu').textContent = gpuName(gpu)
  if (gpu.isFallback) return warn('The browser used a software GPU. Speeds from this run mean nothing.')
  // Laptops with an NVIDIA card also have built-in Intel graphics, and Windows may hand Chrome the slower one.
  if (gpu.vendor === 'intel') {
    warn('This ran on Intel graphics. If the laptop also has an NVIDIA GPU, open Windows Settings > System > Display > Graphics, set this browser to High performance, restart it and run again.')
  }
}

const readMachine = (): string => {
  try {
    return localStorage.getItem(MACHINE_KEY) ?? ''
  } catch {
    return ''
  }
}

/** Keeps the machine name between visits and pages. */
export const rememberMachine = (): HTMLInputElement => {
  const input = element<HTMLInputElement>('machine')
  input.value = readMachine()
  input.addEventListener('input', () => {
    try {
      localStorage.setItem(MACHINE_KEY, input.value)
    } catch {
      // The name is only a convenience.
    }
  })
  return input
}

const flash = (button: HTMLButtonElement, text: string): void => {
  button.dataset.label ??= button.textContent ?? ''
  button.textContent = text
  setTimeout(() => {
    button.textContent = button.dataset.label ?? ''
  }, 1800)
}

const slugify = (text: string): string => text.replace(/[^a-z0-9]+/gi, '-').replace(/^-|-$/g, '').toLowerCase()

/** The results folder's naming: date, machine, browser and test, for example 2026-12-21-rog-flow-x16-chrome159-video-test. */
export const resultName = (machine: string, test: string, date = new Date(), userAgent = navigator.userAgent): string => {
  const day = [date.getFullYear(), date.getMonth() + 1, date.getDate()].map((part) => String(part).padStart(2, '0')).join('-')
  const [, browser = 'browser', version = ''] = userAgent.match(/(Edg|Chrome|Firefox|Version)\/(\d+)/) ?? []
  const browserName = { Edg: 'edge', Version: 'safari' }[browser] ?? browser.toLowerCase()
  return [day, slugify(machine || 'unnamed').slice(0, 50), `${browserName}${version}`, test].join('-')
}

type Exported = { machine: string; test: string; markdown: string; json: string }

/** Connects the copy and save buttons. Saved files land in the repo's results folder. */
export const connectExport = (current: () => Exported): void => {
  const copy = element<HTMLButtonElement>('copy')
  const save = element<HTMLButtonElement>('save')
  copy.addEventListener('click', async () => {
    await navigator.clipboard.writeText(current().markdown)
    flash(copy, 'Copied')
  })
  save.addEventListener('click', async () => {
    const { machine, test, json } = current()
    const response = await fetch('/save-result', { method: 'POST', body: JSON.stringify({ name: resultName(machine, test), json }) })
    flash(save, response.ok ? 'Saved' : 'Could not save')
  })
}

export const isStopped = (error: unknown): boolean => error instanceof DOMException && error.name === 'AbortError'
