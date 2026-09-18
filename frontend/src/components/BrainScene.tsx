import { OrbitControls } from '@react-three/drei'
import { Canvas, ThreeEvent, useFrame, useThree } from '@react-three/fiber'
import { useEffect, useMemo, useRef } from 'react'
import * as THREE from 'three'
import type { ConnectomeLayout, NeuralSnapshot } from '../types'
import { neuronPulse, pulseEnvelope } from '../lib/neuralDisplay'
import { anatomyProjection, isCordNode, type AnatomyScope, type BrainAtlas, type Surface } from '../lib/brainAnatomy'

type BrainSceneProps = {
  layout: ConnectomeLayout | null
  atlas: BrainAtlas | null
  neural?: NeuralSnapshot
  threshold: number
  region: string
  rotating: boolean
  scope: AnatomyScope
  thinking: boolean
  replay: boolean
  pulseKey: string
  connections: boolean
  onSelect: (index: number | null) => void
  onFps?: (fps: number) => void
}

const pulseVertex = `
  attribute float strength;
  attribute vec3 glowColor;
  uniform float pixelRatio;
  uniform float envelope;
  varying vec3 tint;
  varying float intensity;
  void main() {
    intensity = strength * envelope;
    tint = glowColor;
    vec4 view = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * view;
    gl_PointSize = (6.0 + 18.0 * strength) * pixelRatio;
  }
`
const pulseFragment = `
  varying vec3 tint;
  varying float intensity;
  void main() {
    if (intensity < 0.005) discard;
    float radius = length(gl_PointCoord - vec2(0.5)) * 2.0;
    if (radius > 1.0) discard;
    float halo = exp(-radius * radius * 6.0) * 0.35;
    float core = 1.0 - smoothstep(0.04, 0.3, radius);
    gl_FragColor = vec4(mix(tint, vec3(1.0), core * 0.85), (halo + core) * intensity);
  }
`
const dustVertex = `
  uniform float pixelRatio;
  uniform float pointSize;
  varying float depth;
  void main() {
    vec4 view = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * view;
    gl_PointSize = pixelRatio * pointSize;
    depth = clamp((14.0 + view.z) / 5.0, 0.2, 1.0);
  }
`
const dustFragment = `
  uniform vec3 tint;
  uniform float opacity;
  varying float depth;
  void main() {
    float r = length(gl_PointCoord - vec2(0.5)) * 2.0;
    if (r > 1.0) discard;
    gl_FragColor = vec4(tint, opacity * depth * (1.0 - smoothstep(0.3, 1.0, r)));
  }
`
const shellVertex = `
  varying vec3 surfaceNormal;
  void main() {
    surfaceNormal = normalize(normalMatrix * normal);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`
const shellFragment = `
  varying vec3 surfaceNormal;
  void main() {
    float rim = pow(1.0 - abs(normalize(surfaceNormal).z), 2.5);
    gl_FragColor = vec4(0.35, 0.52, 0.62, 0.024 + 0.18 * rim);
  }
`

function AnatomyShell({ surface, project }: { surface: Surface; project: (points: ArrayLike<number>) => Float32Array }) {
  const geometry = useMemo(() => {
    const result = new THREE.BufferGeometry()
    result.setAttribute('position', new THREE.BufferAttribute(project(surface.vertices), 3))
    result.setIndex(new THREE.BufferAttribute(surface.indices, 1))
    result.computeVertexNormals()
    return result
  }, [surface, project])
  useEffect(() => () => geometry.dispose(), [geometry])
  return <mesh geometry={geometry} raycast={() => {}}>
    <shaderMaterial vertexShader={shellVertex} fragmentShader={shellFragment}
      transparent depthWrite={false} side={THREE.FrontSide} />
  </mesh>
}

function SomaPoints({ positions, context = false, onClick }: {
  positions: Float32Array; context?: boolean; onClick?: (event: ThreeEvent<PointerEvent>) => void
}) {
  const { gl } = useThree()
  const uniforms = useMemo(() => ({
    pixelRatio: { value: gl.getPixelRatio() }, pointSize: { value: context ? 1.4 : 2.3 },
    tint: { value: new THREE.Color(context ? '#7598aa' : '#a1bbc6') },
    opacity: { value: context ? .52 : .65 },
  }), [gl, context])
  return <points onClick={onClick} {...(context ? { raycast: () => {} } : {})}>
    <bufferGeometry><bufferAttribute attach="attributes-position" args={[positions, 3]} /></bufferGeometry>
    <shaderMaterial uniforms={uniforms} vertexShader={dustVertex} fragmentShader={dustFragment}
      transparent depthWrite={false} />
  </points>
}

function ActivityPulses({ positions, colors, strengths, edgePositions, enabled, pulseKey }: {
  positions: Float32Array; colors: Float32Array; strengths: Float32Array; edgePositions: Float32Array
  enabled: boolean; pulseKey: string
}) {
  const material = useRef<THREE.ShaderMaterial>(null)
  const lines = useRef<THREE.LineBasicMaterial>(null)
  const received = useRef(-100)
  const { gl, clock } = useThree()
  const uniforms = useMemo(() => ({ pixelRatio: { value: gl.getPixelRatio() }, envelope: { value: 0 } }), [gl])
  // Only a new model step (or an explicitly selected replay frame) starts a pulse.
  // Changing filters, FPS, or a stored high rate must never restart it.
  useEffect(() => { if (enabled) received.current = clock.elapsedTime }, [pulseKey, enabled, clock])
  useFrame(() => {
    const envelope = enabled ? pulseEnvelope(clock.elapsedTime - received.current) : 0
    if (material.current) {
      material.current.uniforms.envelope.value = envelope
      material.current.uniforms.pixelRatio.value = gl.getPixelRatio()
    }
    if (lines.current) lines.current.opacity = envelope * .18
  })
  return <>
    <points raycast={() => {}}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[positions, 3]} />
        <bufferAttribute attach="attributes-glowColor" args={[colors, 3]} />
        <bufferAttribute attach="attributes-strength" args={[strengths, 1]} />
      </bufferGeometry>
      <shaderMaterial ref={material} uniforms={uniforms} vertexShader={pulseVertex} fragmentShader={pulseFragment}
        transparent blending={THREE.AdditiveBlending} depthWrite={false} depthTest={false} toneMapped={false} />
    </points>
    {edgePositions.length > 0 && <lineSegments raycast={() => {}}>
      <bufferGeometry><bufferAttribute attach="attributes-position" args={[edgePositions, 3]} /></bufferGeometry>
      <lineBasicMaterial ref={lines} color="#97b3c1" transparent opacity={0} depthWrite={false} />
    </lineSegments>}
  </>
}

function NeuralAnatomy(props: BrainSceneProps & { layout: ConnectomeLayout }) {
  const { layout, atlas, scope, region, neural, threshold } = props
  const group = useRef<THREE.Group>(null)
  const indices = useMemo(() => layout.nodes.map((_, index) => index).filter((index) =>
    (scope === 'cns' || !isCordNode(layout.nodes[index]))
    && (region === 'all' || layout.nodes[index].region === region)), [layout, scope, region])
  const registered = !!atlas && layout.biological && layout.nodes.every((node) => node.raw_position?.length === 3)
  const project = useMemo(() => {
    const reference = registered && atlas
      ? scope === 'brain' ? atlas.brainSomas : Float32Array.from([...atlas.brainSomas, ...atlas.cordSomas])
      : Float32Array.from(indices.flatMap((index) => layout.nodes[index].position))
    return anatomyProjection(reference, scope)
  }, [atlas, registered, scope, layout, indices])
  const allPositions = useMemo(() => project(layout.nodes.flatMap((node) =>
    registered ? node.raw_position! : node.position)), [layout, project, registered])
  const positions = useMemo(() => Float32Array.from(indices.flatMap((index) =>
    Array.from(allPositions.slice(index * 3, index * 3 + 3)))), [allPositions, indices])
  const context = useMemo(() => registered && atlas
    ? project(scope === 'brain' ? atlas.brainSomas : Float32Array.from([...atlas.brainSomas, ...atlas.cordSomas]))
    : null, [atlas, registered, project, scope])
  const pulses = useMemo(() => {
    const colors = new Float32Array(indices.length * 3), strengths = new Float32Array(indices.length)
    const warmer = new THREE.Color('#ffe4b5'), cooler = new THREE.Color('#a3dbff')
    indices.forEach((nodeIndex, displayIndex) => {
      const source = layout.nodes[nodeIndex].source_index ?? nodeIndex
      const pulse = neuronPulse(neural?.delta?.[source] ?? 0, threshold)
      strengths[displayIndex] = pulse.strength
      ;(pulse.decreasing ? cooler : warmer).toArray(colors, displayIndex * 3)
    })
    return { colors, strengths }
  }, [indices, layout, neural, threshold])
  const edgePositions = useMemo(() => {
    if (!props.connections || !neural?.delta) return new Float32Array()
    const visible = new Set(indices)
    const change = (index: number) => Math.abs(neural.delta?.[layout.nodes[index].source_index ?? index] ?? 0)
    const edges = (layout.edges ?? []).filter(([from, to]) => visible.has(from) && visible.has(to)
      && change(from) >= threshold && change(to) >= threshold)
      .sort((a, b) => (change(b[0]) + change(b[1])) - (change(a[0]) + change(a[1]))).slice(0, 36)
    return Float32Array.from(edges.flatMap(([from, to]) => [
      ...allPositions.slice(from * 3, from * 3 + 3), ...allPositions.slice(to * 3, to * 3 + 3),
    ]))
  }, [props.connections, neural, layout, indices, threshold, allPositions])

  useFrame((_, delta) => {
    if (group.current && props.rotating) group.current.rotation.y += delta * .08
  })
  function select(event: ThreeEvent<PointerEvent>) {
    event.stopPropagation()
    props.onSelect(typeof event.index === 'number' ? indices[event.index] : null)
  }
  return <group ref={group}>
    {registered && atlas && <>
      <AnatomyShell surface={atlas.brain} project={project} />
      {scope === 'cns' && <AnatomyShell surface={atlas.cord} project={project} />}
    </>}
    {context && <SomaPoints positions={context} context />}
    <SomaPoints positions={positions} onClick={select} />
    <ActivityPulses positions={positions} colors={pulses.colors} strengths={pulses.strengths}
      edgePositions={edgePositions} enabled={props.thinking} pulseKey={props.pulseKey} />
  </group>
}

function FrameAndCamera({ onSample }: { onSample?: (fps: number) => void }) {
  const frames = useRef(0), elapsed = useRef(0)
  const { camera, size, raycaster } = useThree()
  useEffect(() => { raycaster.params.Points.threshold = .055 }, [raycaster])
  useEffect(() => {
    if (camera instanceof THREE.OrthographicCamera) {
      camera.zoom = Math.min(size.width / 7.35, size.height / 5.3)
      camera.updateProjectionMatrix()
    }
  }, [camera, size.width, size.height])
  useFrame((_, delta) => {
    frames.current++; elapsed.current += delta
    if (elapsed.current < 1) return
    onSample?.(frames.current / elapsed.current)
    frames.current = 0; elapsed.current = 0
  })
  return null
}

export function BrainScene(props: BrainSceneProps) {
  return <Canvas orthographic dpr={[1, 1.7]} camera={{ position: [0, 0, 12], zoom: 55, near: .1, far: 100 }}
    gl={{ antialias: true }} onPointerMissed={() => props.onSelect(null)}>
    <color attach="background" args={['#111b22']} />
    {props.layout && <NeuralAnatomy {...props} layout={props.layout} />}
    <FrameAndCamera onSample={props.onFps} />
    <OrbitControls makeDefault enableDamping enablePan={false} minZoom={25} maxZoom={180} />
  </Canvas>
}
