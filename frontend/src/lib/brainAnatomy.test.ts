import { describe, expect, it } from 'vitest'
import { anatomyProjection, decodeSurface, isCordNode } from './brainAnatomy'

describe('registered MaleCNS anatomy', () => {
  it('separates the brain and cord using source annotations', () => {
    const node = { id: 42, position: [0, 0, 0] as [number, number, number] }
    expect(isCordNode({ ...node, superclass: 'ascending_neuron' })).toBe(true)
    expect(isCordNode({ ...node, region: 'T2' })).toBe(true)
    expect(isCordNode({ ...node, superclass: 'descending_neuron' })).toBe(false)
    expect(isCordNode({ ...node, superclass: 'cb_intrinsic' })).toBe(false)
  })
  it('uses one rigid transform, preserving all relative distances', () => {
    const raw = new Float32Array([0, 0, 0, 10, 20, 30, 30, 20, 10])
    for (const scope of ['brain', 'cns'] as const) {
      const project = anatomyProjection(raw, scope)
      const display = project(raw)
      const distance = (values: Float32Array, a: number, b: number) =>
        Math.hypot(...[0, 1, 2].map((axis) => values[a * 3 + axis] - values[b * 3 + axis]))
      expect(distance(display, 0, 1) / distance(raw, 0, 1))
        .toBeCloseTo(distance(display, 1, 2) / distance(raw, 1, 2))
      expect(Array.from(project(raw))).toEqual(Array.from(display))
    }
  })
  it('rejects corrupt or out-of-bounds meshes', () => {
    expect(() => decodeSurface(new ArrayBuffer(3))).toThrow()
    const buffer = new ArrayBuffer(8 + 3 * 12 + 12)
    new Uint32Array(buffer, 0, 2).set([3, 1])
    new Uint32Array(buffer, 44, 3).set([0, 1, 99])
    expect(() => decodeSurface(buffer)).toThrow()
  })
})
