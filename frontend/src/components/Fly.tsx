import { useFrame } from '@react-three/fiber'
import { useEffect, useMemo, useRef, type RefObject } from 'react'
import * as THREE from 'three'
import { animationProgress, boardSeating, BOARD_SURFACE, pieceHeight, squareCoordinates, type PieceColor } from '../lib/choreography'
import { prefersReducedMotion } from '../lib/motion'
import type { FlyAnimation } from '../types'

type FlyProps = { animation?: FlyAnimation; lastMove?: string | null; color: PieceColor }
const SCALE = 0.8
const UP = new THREE.Vector3(0, 1, 0)

function placeSegment(mesh: THREE.Mesh | null, from: THREE.Vector3, to: THREE.Vector3) {
  if (!mesh) return
  mesh.position.copy(from).add(to).multiplyScalar(0.5)
  const direction = to.clone().sub(from)
  mesh.scale.y = Math.max(0.001, direction.length())
  mesh.quaternion.setFromUnitVectors(UP, direction.normalize())
}

function Rod({ from, to, radius = 0.014, color = '#38240f' }: {
  from: [number, number, number]; to: [number, number, number]; radius?: number; color?: string
}) {
  const transform = useMemo(() => {
    const a = new THREE.Vector3(...from)
    const b = new THREE.Vector3(...to)
    return { position: a.clone().add(b).multiplyScalar(0.5), quaternion: new THREE.Quaternion().setFromUnitVectors(UP, b.clone().sub(a).normalize()), length: a.distanceTo(b) }
  }, [from, to])
  return <mesh position={transform.position} quaternion={transform.quaternion} castShadow>
    <cylinderGeometry args={[radius * 0.45, radius, transform.length, 5]} />
    <meshStandardMaterial color={color} roughness={0.9} />
  </mesh>
}

function Wing({ side }: { side: number }) {
  const shape = useMemo(() => {
    const outline = new THREE.Shape()
    outline.moveTo(0, 0)
    outline.bezierCurveTo(0.12, -0.24, 0.75, -0.4, 1.24, -0.2)
    outline.bezierCurveTo(1.75, 0.05, 1.91, 0.53, 1.59, 0.68)
    outline.bezierCurveTo(1.09, 0.83, 0.4, 0.37, 0, 0)
    return outline
  }, [])
  const veins = useMemo(() => {
    const lines: THREE.Vector3[] = []
    for (let index = 0; index < 6; index++) {
      const curve = new THREE.QuadraticBezierCurve3(new THREE.Vector3(0, 0.008, 0), new THREE.Vector3(0.72, 0.008, -0.15 + index * 0.09), new THREE.Vector3(1.68 - Math.abs(index - 2.5) * 0.06, 0.008, -0.17 + index * 0.145))
      const points = curve.getPoints(12)
      for (let point = 1; point < points.length; point++) lines.push(points[point - 1], points[point])
    }
    for (let index = 1; index < 9; index++) {
      const x = index * 0.17
      lines.push(new THREE.Vector3(x, 0.009, -0.18 + x * 0.08), new THREE.Vector3(x + 0.07, 0.009, 0.4 * x))
    }
    return new THREE.BufferGeometry().setFromPoints(lines)
  }, [])
  return <group scale={[side, 1, 1]} rotation={[0, -0.48, 0]}>
    <mesh rotation={[Math.PI / 2, 0, 0]} castShadow>
      <shapeGeometry args={[shape, 20]} />
      <meshStandardMaterial color="#171610" transparent opacity={0.9} roughness={0.8} metalness={0.04} side={THREE.DoubleSide} depthWrite={false} />
    </mesh>
    <lineSegments geometry={veins}><lineBasicMaterial color="#918673" transparent opacity={0.52} /></lineSegments>
  </group>
}

function ArticulatedLeg({ side, row, grip }: { side: number; row: number; grip: RefObject<THREE.Vector3 | null> }) {
  const upper = useRef<THREE.Mesh>(null)
  const lower = useRef<THREE.Mesh>(null)
  const foot = useRef<THREE.Mesh>(null)
  const knee = useRef<THREE.Mesh>(null)
  const claw = useRef<THREE.Group>(null)
  useFrame(({ clock }) => {
    const shoulder = new THREE.Vector3(side * 0.31, -0.22, 0.45 - row * 0.42)
    let elbow: THREE.Vector3
    let ankle: THREE.Vector3
    let tip: THREE.Vector3
    if (row === 0 && grip.current) {
      tip = grip.current.clone().add(new THREE.Vector3(side * 0.2, 0, 0))
      elbow = shoulder.clone().lerp(tip, 0.42).add(new THREE.Vector3(side * 0.4, 0.12, 0.17))
      ankle = shoulder.clone().lerp(tip, 0.85).add(new THREE.Vector3(side * 0.1, -0.03, 0.1))
    } else {
      const sway = Math.sin(clock.elapsedTime * 2.7 + row * 1.3 + side) * 0.07
      elbow = new THREE.Vector3(side * (0.62 + row * 0.1), -0.55 + sway, 0.6 - row * 0.62)
      ankle = new THREE.Vector3(side * (0.68 + row * 0.18), -1.23 + sway, 0.8 - row * 0.78)
      tip = ankle.clone().add(new THREE.Vector3(side * 0.18, -0.17, 0.13))
    }
    placeSegment(upper.current, shoulder, elbow)
    placeSegment(lower.current, elbow, ankle)
    placeSegment(foot.current, ankle, tip)
    knee.current?.position.copy(elbow)
    claw.current?.position.copy(tip)
  })
  return <group>
    <mesh ref={upper} castShadow><cylinderGeometry args={[0.066, 0.09, 1, 9]} /><meshStandardMaterial color="#a36826" roughness={0.6} /></mesh>
    <mesh ref={lower} castShadow><cylinderGeometry args={[0.039, 0.057, 1, 8]} /><meshStandardMaterial color="#ae762d" roughness={0.63} /></mesh>
    <mesh ref={foot} castShadow><cylinderGeometry args={[0.022, 0.038, 1, 7]} /><meshStandardMaterial color="#6a421e" roughness={0.7} /></mesh>
    <mesh ref={knee}><sphereGeometry args={[0.079, 10, 8]} /><meshStandardMaterial color="#4d3017" roughness={0.7} /></mesh>
    <group ref={claw}><Rod from={[0, 0, 0]} to={[-0.06, -0.08, 0.05]} radius={0.019} /><Rod from={[0, 0, 0]} to={[0.06, -0.08, 0.05]} radius={0.019} /></group>
  </group>
}

/** Procedural fruit fly modeled after the user's amber-bodied reference. */
export function Fly({ animation, lastMove, color }: FlyProps) {
  const seat = useMemo(() => boardSeating(null, color), [color])
  const root = useRef<THREE.Group>(null)
  const leftWing = useRef<THREE.Group>(null)
  const rightWing = useRef<THREE.Group>(null)
  const grip = useRef<THREE.Vector3 | null>(null)
  const started = useRef(Date.now())
  const flightOrigin = useRef(new THREE.Vector3(...seat.home))
  const state = animation?.state ?? 'idle'
  const reducedMotion = useMemo(prefersReducedMotion, [])
  const rest = useMemo(() => new THREE.Vector3(...seat.home), [seat])
  const bristles = useMemo(() => Array.from({ length: 24 }, (_, index) => {
    const angle = index * 2.399963
    const y = 0.1 + (index % 5) * 0.083
    const radius = Math.sqrt(Math.max(0, 1 - (y / 0.53) ** 2))
    const start: [number, number, number] = [Math.cos(angle) * 0.52 * radius, y, Math.sin(angle) * 0.57 * radius]
    const end: [number, number, number] = [start[0] * 1.2, y + 0.15, start[2] * 1.16 - 0.05]
    return { start, end }
  }), [])
  useEffect(() => {
    started.current = Date.now()
    if (root.current) flightOrigin.current.copy(root.current.position)
  }, [animation?.source, animation?.target, animation?.started_at, lastMove, state])

  useFrame(({ clock }, delta) => {
    if (!root.current) return
    const time = clock.elapsedTime
    const source = squareCoordinates(animation?.source ?? lastMove?.slice(0, 2))
    const target = squareCoordinates(animation?.target ?? lastMove?.slice(2, 4))
    const hover = reducedMotion ? 0 : Math.sin(time * 3.8) * 0.045 + Math.sin(time * 8) * 0.014
    const moving = state === 'moving'
    const reaching = state === 'hovering' || state === 'selecting' || moving
    const pieceY = BOARD_SURFACE + pieceHeight(animation?.piece_type) * 0.83
    const p = animation?.replay ? 1 : animationProgress(animation, Date.now(), started.current)
    const piece = source ? new THREE.Vector3(source[0], pieceY, source[1]) : null
    if (moving && piece && target) {
      piece.x = THREE.MathUtils.lerp(source![0], target[0], p)
      piece.z = THREE.MathUtils.lerp(source![1], target[1], p)
      piece.y += Math.sin(p * Math.PI) * 0.14
    }
    let desired = rest.clone()
    const yaw = seat.yaw
    if ((state === 'flying' || reaching) && piece) {
      desired.copy(piece).add(new THREE.Vector3(-Math.sin(yaw) * 0.77, 1.16 + hover, -Math.cos(yaw) * 0.77))
      if (state === 'flying' && !animation?.replay) {
        desired.lerpVectors(flightOrigin.current, desired, p)
        desired.y += Math.sin(p * Math.PI) * 0.48
      }
    } else if (state === 'thinking') desired.add(new THREE.Vector3(Math.sin(time * 0.6) * 0.12, 0.25 + hover, 0))
    else if (state === 'win') desired.add(new THREE.Vector3(Math.sin(time) * 0.25, 0.6 + hover, 0))
    else if (state === 'loss') desired.y = 1.65 + hover
    else desired.y += hover
    if (moving || state === 'flying' || animation?.replay) root.current.position.copy(desired)
    else root.current.position.lerp(desired, 1 - Math.exp(-delta * 5))
    const yawDelta = Math.atan2(Math.sin(yaw - root.current.rotation.y), Math.cos(yaw - root.current.rotation.y))
    root.current.rotation.y += yawDelta * (1 - Math.exp(-delta * 7))
    root.current.rotation.z = reducedMotion || moving ? 0 : Math.sin(time * 2.1) * 0.025
    root.current.updateMatrixWorld(true)
    if (reaching && piece) {
      const localGrip = root.current.worldToLocal(piece.clone())
      if (!grip.current) grip.current = new THREE.Vector3(0, -1.1, 0.7)
      grip.current.lerp(localGrip, moving || animation?.replay ? 1 : 1 - Math.exp(-delta * 8))
    } else grip.current = null
    const beat = reducedMotion ? 0.1 : Math.sin(time * 43) * (reaching ? 0.18 : 0.43)
    if (leftWing.current) leftWing.current.rotation.z = 0.25 + beat
    if (rightWing.current) rightWing.current.rotation.z = -0.25 - beat
  })

  return <group ref={root} scale={SCALE} position={seat.home} rotation={[0, seat.yaw, 0]}>
    <mesh scale={[0.58, 0.52, 0.66]} castShadow><sphereGeometry args={[1, 28, 20]} /><meshStandardMaterial color="#bf822e" roughness={0.58} metalness={0.04} /></mesh>
    <mesh position={[0, -0.11, -0.91]} rotation={[-0.1, 0, 0]} scale={[0.45, 0.37, 0.9]} castShadow><sphereGeometry args={[1, 24, 18]} /><meshStandardMaterial color="#94642b" roughness={0.66} /></mesh>
    {[0, 1, 2, 3, 4].map((index) => {
      const z = -0.65 - index * 0.23
      const radius = 0.45 * Math.sqrt(1 - ((z + 0.91) / 0.9) ** 2) + 0.008
      return <mesh key={index} position={[0, -0.11, z]} scale={[1, 0.83, 1]} castShadow>
        <torusGeometry args={[radius, 0.032, 6, 28]} /><meshStandardMaterial color="#392a1b" roughness={0.75} />
      </mesh>
    })}
    <mesh position={[0, -0.04, 0.76]} scale={[0.46, 0.42, 0.39]} castShadow><sphereGeometry args={[1, 24, 18]} /><meshStandardMaterial color="#bd893e" roughness={0.7} /></mesh>
    {[-1, 1].map((side) => <group key={side}>
      <mesh position={[side * 0.335, 0.025, 0.88]} rotation={[0, side * 0.28, 0]} scale={[0.26, 0.35, 0.31]} castShadow>
        <icosahedronGeometry args={[1, 3]} /><meshStandardMaterial color="#a92e21" roughness={0.42} metalness={0.1} flatShading />
      </mesh>
      <mesh position={[side * 0.12, 0.12, 1.105]} scale={[0.09, 0.13, 0.075]}><sphereGeometry args={[1, 12, 8]} /><meshStandardMaterial color="#8b5b28" /></mesh>
      <Rod from={[side * 0.12, 0.21, 1.09]} to={[side * 0.24, 0.47, 1.22]} radius={0.02} />
      <Rod from={[side * 0.24, 0.47, 1.22]} to={[side * 0.29, 0.55, 1.16]} radius={0.011} />
      <mesh position={[side * 0.09, -0.35, 0.95]} scale={[0.11, 0.16, 0.09]}><sphereGeometry args={[1, 12, 8]} /><meshStandardMaterial color="#5e3a1b" /></mesh>
      {[0, 1, 2].map((row) => <ArticulatedLeg key={row} side={side} row={row} grip={grip} />)}
    </group>)}
    <group ref={leftWing} position={[-0.31, 0.32, -0.2]}><Wing side={-1} /></group>
    <group ref={rightWing} position={[0.31, 0.32, -0.2]}><Wing side={1} /></group>
    {bristles.map(({ start, end }, index) => <Rod key={index} from={start} to={end} radius={0.012} color="#211c14" />)}
  </group>
}
