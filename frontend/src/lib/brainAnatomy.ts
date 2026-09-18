import type { ConnectomeNode } from '../types'

export type AnatomyScope = 'brain' | 'cns'
export type Surface = { vertices: Float32Array; indices: Uint32Array }
export type BrainAtlas = {
  brain: Surface; cord: Surface
  brainSomas: Float32Array; cordSomas: Float32Array
}

const cordClasses = new Set(['ascending_neuron', 'efferent_ascending', 'sensory_ascending',
  'vnc_intrinsic', 'vnc_motor', 'vnc_sensory', 'vnc_efferent', 'vnc_endocrine', 'vnc_tbc'])

export function isCordNode(node: ConnectomeNode) {
  if (node.superclass) return cordClasses.has(node.superclass)
  return /^(T[1-3]|A\d+)$/.test(node.region ?? '')
}

export function decodeSurface(buffer: ArrayBuffer): Surface {
  if (buffer.byteLength < 8) throw new Error('Incomplete anatomy surface')
  const header = new DataView(buffer)
  const count = header.getUint32(0, true)
  const faces = header.getUint32(4, true)
  if (buffer.byteLength !== 8 + count * 12 + faces * 12) throw new Error('Invalid anatomy surface')
  const vertices = new Float32Array(buffer, 8, count * 3)
  const indices = new Uint32Array(buffer, 8 + count * 12, faces * 3)
  if (indices.some((index) => index >= count) || vertices.some((value) => !Number.isFinite(value))) {
    throw new Error('Invalid anatomy coordinates')
  }
  return { vertices, indices }
}

let atlasPromise: Promise<BrainAtlas> | undefined
export function loadBrainAtlas() {
  if (!atlasPromise) atlasPromise = Promise.all(
    ['brain-shell', 'cord-shell', 'brain-somas', 'cord-somas'].map(async (name) => {
      const response = await fetch(`/anatomy/${name}.bin`)
      if (!response.ok) throw new Error('Anatomical context unavailable')
      return response.arrayBuffer()
    }),
  ).then(([brain, cord, brainSomas, cordSomas]) => ({
    brain: decodeSurface(brain), cord: decodeSurface(cord),
    brainSomas: new Float32Array(brainSomas), cordSomas: new Float32Array(cordSomas),
  })).catch((error) => { atlasPromise = undefined; throw error })
  return atlasPromise
}

/** Rigid orientation + a single shared scale. Never reshape/reposition individual neurons. */
export function anatomyProjection(reference: Float32Array, scope: AnatomyScope) {
  const orient = (x: number, y: number, z: number): [number, number, number] => scope === 'brain'
    ? [x, -y, -z]
    : [x, -0.55 * y - Math.sqrt(1 - .55 ** 2) * z, Math.sqrt(1 - .55 ** 2) * y - .55 * z]
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < reference.length; i += 3) {
    orient(reference[i], reference[i + 1], reference[i + 2]).forEach((v, axis) => {
      min[axis] = Math.min(min[axis], v); max[axis] = Math.max(max[axis], v)
    })
  }
  const center = reference.length ? min.map((value, axis) => (value + max[axis]) / 2) : [0, 0, 0]
  const span = reference.length ? Math.max((max[0] - min[0]) / 6.4, (max[1] - min[1]) / 4.3, (max[2] - min[2]) / 4.5, 1e-6) : 1
  return (points: ArrayLike<number>) => {
    const output = new Float32Array(points.length)
    for (let i = 0; i < points.length; i += 3) {
      orient(points[i], points[i + 1], points[i + 2]).forEach((v, axis) => {
        output[i + axis] = (v - center[axis]) / span
      })
    }
    return output
  }
}
