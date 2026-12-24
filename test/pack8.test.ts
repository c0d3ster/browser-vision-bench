import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { toHalf, unpack8 } from '../src/lib/pack8'

// scripts/test_pack8.py expects the same from the Python side.
const TINY_REBUILT = '88bb869f835abc88ddf526973c024457d355e97bbb258be1a03280c3597913e9'

const fixture = (name: string): Uint8Array => new Uint8Array(readFileSync(new URL(`./fixtures/${name}`, import.meta.url)))

describe('unpack8', () => {
  it('rebuilds a packed model byte for byte as Python does', () => {
    const model = unpack8(fixture('tiny-fp16.pack8'))
    expect(model.length).toBe(fixture('tiny-fp16.onnx').length)
    expect(createHash('sha256').update(model).digest('hex')).toBe(TINY_REBUILT)
  })

  it('refuses a file that is something else', () => {
    const other = new TextEncoder().encode('....{"format":"other"}')
    new DataView(other.buffer).setUint32(0, other.length - 4, true)
    expect(() => unpack8(other)).toThrow('not a pack8 file')
  })
})

describe('toHalf', () => {
  it('rounds to the nearest, and ties to even, down to the tiniest numbers', () => {
    const cases = [1, -2.5, 65504, 70000, 2 ** -24, 2 ** -26, 1 + 2 ** -11, 1 + 3 * 2 ** -11, 2 ** -14 - 2 ** -26]
    expect(cases.map(toHalf)).toEqual([0x3c00, 0xc100, 0x7bff, 0x7c00, 1, 0, 0x3c00, 0x3c02, 0x0400])
  })
})
