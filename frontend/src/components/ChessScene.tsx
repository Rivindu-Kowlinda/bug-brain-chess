import { ContactShadows, OrbitControls } from '@react-three/drei'
import { Canvas, ThreeEvent, useFrame, useThree } from '@react-three/fiber'
import { Chess, Color, PieceSymbol, Square } from 'chess.js'
import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { animationProgress, boardSeating, moveOrigin, PIECE_BASE_Y, smoothProgress } from '../lib/choreography'
import { prefersReducedMotion } from '../lib/motion'
import type { FlyAnimation } from '../types'
import { Fly } from './Fly'

type ChessSceneProps = {
  fen: string
  lastMove?: string | null
  flyAnimation?: FlyAnimation
  disabled?: boolean
  humanColor?: 'white' | 'black' | null
  flyColor?: string | null
  onMove: (uci: string) => void
}

function squareVector(square: string, height = 0): THREE.Vector3 {
  return new THREE.Vector3(square.charCodeAt(0) - 97 - 3.5, height, Number(square[1]) - 1 - 3.5)
}

function ResponsiveCamera() {
  const { camera, size } = useThree()
  useEffect(() => {
    if (!(camera instanceof THREE.PerspectiveCamera)) return
    const aspect = size.width / Math.max(1, size.height)
    camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(
      Math.tan(THREE.MathUtils.degToRad(42 / 2)) * Math.max(1, 1.15 / aspect),
    ))
    camera.updateProjectionMatrix()
  }, [camera, size.width, size.height])
  return null
}

function BoardCoordinates() {
  const texture = useMemo(() => {
    const canvas = document.createElement('canvas')
    canvas.width = canvas.height = 1024
    const context = canvas.getContext('2d')!
    context.fillStyle = '#c6b391'
    context.font = '21px Georgia, serif'
    context.textAlign = 'center'
    context.textBaseline = 'middle'
    const label = (text: string, x: number, z: number, rotation: number) => {
      context.save()
      context.translate((x + 4.6) / 9.2 * 1024, (z + 4.6) / 9.2 * 1024)
      context.rotate(rotation)
      context.fillText(text, 0, 0)
      context.restore()
    }
    for (let i = 0; i < 8; i++) {
      label(String.fromCharCode(97 + i), i - 3.5, -4.3, Math.PI)
      label(String.fromCharCode(97 + i), i - 3.5, 4.3, 0)
      label(String(i + 1), 4.3, i - 3.5, -Math.PI / 2)
      label(String(i + 1), -4.3, i - 3.5, Math.PI / 2)
    }
    const result = new THREE.CanvasTexture(canvas)
    result.colorSpace = THREE.SRGBColorSpace
    return result
  }, [])
  useEffect(() => () => texture.dispose(), [texture])
  return <mesh position={[0, 0.28, 0]} rotation={[-Math.PI / 2, 0, 0]}>
    <planeGeometry args={[9.2, 9.2]} />
    <meshBasicMaterial map={texture} transparent depthWrite={false} />
  </mesh>
}

function ChessPiece({
  type,
  color,
  square,
  lastMove,
  animation,
  onSelect,
}: {
  type: PieceSymbol
  color: Color
  square: string
  lastMove?: string | null
  animation?: FlyAnimation
  onSelect: () => void
}) {
  const group = useRef<THREE.Group>(null)
  const destination = useMemo(() => squareVector(square, PIECE_BASE_Y), [square])
  const sourceSquare = moveOrigin(square, type, lastMove)
  const isMovedPiece = sourceSquare !== null
  const reducedMotion = useMemo(prefersReducedMotion, [])
  const started = useRef(Date.now())
  const origin = useRef(destination.clone())

  useEffect(() => {
    if (!group.current) return
    const start = isMovedPiece && !reducedMotion && !animation?.replay
      ? squareVector(sourceSquare!, PIECE_BASE_Y) : destination
    started.current = Date.now()
    origin.current.copy(start)
    group.current.position.copy(start)
  }, [destination, isMovedPiece, sourceSquare, lastMove, reducedMotion, animation?.replay])

  useFrame(() => {
    if (!group.current) return
    const movingWithFly = animation?.state === 'moving' && isMovedPiece
    const progress = reducedMotion || animation?.replay ? 1 : movingWithFly
      ? animationProgress(animation, Date.now(), started.current)
      : smoothProgress((Date.now() - started.current) / 440)
    group.current.position.lerpVectors(origin.current, destination, progress)
    // The lift is a bounded function of horizontal move progress. At rest the
    // piece base is exactly on the tile; vertical distance cannot prolong it.
    if (origin.current.distanceToSquared(destination) > 0.0001) {
      group.current.position.y = PIECE_BASE_Y + Math.sin(progress * Math.PI) * 0.14
    }
  })

  const material = (
    <meshStandardMaterial
      color={color === 'w' ? '#f0e8d6' : '#343530'}
      roughness={0.34}
      metalness={0.08}
    />
  )

  const crown = type === 'q' || type === 'k'
  return (
    <group ref={group} scale={0.74} onClick={(event) => { event.stopPropagation(); onSelect() }}>
      <mesh castShadow receiveShadow position={[0, 0.08, 0]}>{material}<cylinderGeometry args={[0.48, 0.56, 0.18, 28]} /></mesh>
      <mesh castShadow position={[0, 0.23, 0]}>{material}<cylinderGeometry args={[0.34, 0.46, 0.16, 28]} /></mesh>
      {type === 'p' && (
        <>
          <mesh castShadow position={[0, 0.58, 0]}>{material}<cylinderGeometry args={[0.18, 0.29, 0.62, 20]} /></mesh>
          <mesh castShadow position={[0, 1.0, 0]}>{material}<sphereGeometry args={[0.27, 24, 18]} /></mesh>
        </>
      )}
      {type === 'r' && (
        <>
          <mesh castShadow position={[0, 0.65, 0]}>{material}<cylinderGeometry args={[0.3, 0.36, 0.82, 16]} /></mesh>
          <mesh castShadow position={[0, 1.12, 0]}>{material}<cylinderGeometry args={[0.39, 0.34, 0.19, 24]} /></mesh>
          {[0, 1, 2, 3, 4, 5].map((index) => <mesh key={index} castShadow position={[Math.cos(index * Math.PI / 3) * 0.29, 1.28, Math.sin(index * Math.PI / 3) * 0.29]} rotation={[0, -index * Math.PI / 3, 0]}>{material}<boxGeometry args={[0.17, 0.17, 0.17]} /></mesh>)}
        </>
      )}
      {type === 'n' && (
        <>
          <mesh castShadow position={[0, 0.8, 0.03]} rotation={[0.23, 0, 0]} scale={[0.78, 1, 1]}>{material}<capsuleGeometry args={[0.26, 0.67, 8, 18]} /></mesh>
          <mesh castShadow position={[0, 1.22, -0.16]} rotation={[-0.58, 0, 0]} scale={[0.66, 1, 1]}>{material}<capsuleGeometry args={[0.27, 0.42, 8, 18]} /></mesh>
          <mesh castShadow position={[0, 1.52, 0]}>{material}<coneGeometry args={[0.12, 0.28, 4]} /></mesh>
          {[-1, 1].map((side) => <mesh key={side} position={[side * 0.178, 1.3, -0.27]}><sphereGeometry args={[0.035, 8, 6]} /><meshStandardMaterial color={color === 'w' ? '#4c463a' : '#b6af98'} /></mesh>)}
        </>
      )}
      {type === 'b' && (
        <>
          <mesh castShadow position={[0, 0.7, 0]}>{material}<coneGeometry args={[0.34, 1.0, 24]} /></mesh>
          <mesh castShadow position={[0, 1.25, 0]}>{material}<sphereGeometry args={[0.25, 20, 14]} /></mesh>
          <mesh castShadow position={[0, 1.52, 0]}>{material}<coneGeometry args={[0.12, 0.28, 16]} /></mesh>
        </>
      )}
      {crown && (
        <>
          <mesh castShadow position={[0, 0.74, 0]}>{material}<cylinderGeometry args={[0.24, 0.38, type === 'k' ? 1.02 : 0.9, 24]} /></mesh>
          <mesh castShadow position={[0, 1.26, 0]}>{material}<sphereGeometry args={[0.3, 24, 16]} /></mesh>
          {type === 'q' ? (
            <mesh castShadow position={[0, 1.55, 0]}>{material}<coneGeometry args={[0.32, 0.38, 7]} /></mesh>
          ) : (
            <group position={[0, 1.58, 0]}>
              <mesh castShadow>{material}<boxGeometry args={[0.12, 0.45, 0.12]} /></mesh>
              <mesh castShadow position={[0, 0.1, 0]}>{material}<boxGeometry args={[0.38, 0.12, 0.12]} /></mesh>
            </group>
          )}
        </>
      )}
    </group>
  )
}

function Board({ fen, lastMove, disabled, humanColor, flyColor, onMove, flyAnimation }: ChessSceneProps) {
  const seat = boardSeating(humanColor, flyColor)
  const chess = useMemo(() => {
    try { return new Chess(fen) } catch { return new Chess() }
  }, [fen])
  const [selected, setSelected] = useState<Square | null>(null)
  const legalTargets = useMemo(() => {
    if (!selected) return new Set<string>()
    return new Set(chess.moves({ square: selected, verbose: true }).map((move) => move.to))
  }, [chess, selected])
  const checkedKing = useMemo(() => {
    if (!chess.inCheck()) return null
    const color = chess.turn()
    for (const rank of chess.board()) {
      const king = rank.find((piece) => piece?.type === 'k' && piece.color === color)
      if (king) return king.square
    }
    return null
  }, [chess])

  useEffect(() => setSelected(null), [fen])

  function choose(square: Square) {
    if (disabled) return
    const expected = humanColor === 'black' ? 'b' : 'w'
    if (humanColor && chess.turn() !== expected) return
    if (selected && legalTargets.has(square)) {
      const promotion = chess.get(selected)?.type === 'p' && (square[1] === '1' || square[1] === '8') ? 'q' : ''
      onMove(`${selected}${square}${promotion}`)
      setSelected(null)
      return
    }
    const piece = chess.get(square)
    setSelected(piece && piece.color === chess.turn() ? square : null)
  }

  const pieces = chess.board().flat().filter(Boolean)
  return (
    <>
      <ResponsiveCamera />
      <ambientLight intensity={1.15} />
      <hemisphereLight args={['#fff5df', '#6e6250', 1.1]} />
      <directionalLight position={[-4, 11, -5]} intensity={2.7} color="#fff7e6" castShadow shadow-mapSize={[1536, 1536]} shadow-bias={-0.00025} shadow-normalBias={0.015} shadow-camera-left={-8} shadow-camera-right={8} shadow-camera-top={8} shadow-camera-bottom={-8} />
      <directionalLight position={[6, 6, 4]} intensity={1.1} color="#e5ebf3" />
      <group>
        <BoardCoordinates />
        <mesh position={[0, 0, 0]} receiveShadow castShadow>
          <boxGeometry args={[9.2, 0.55, 9.2]} />
          <meshStandardMaterial color="#41362b" roughness={0.5} metalness={0.08} />
        </mesh>
        {Array.from({ length: 64 }, (_, index) => {
          const file = index % 8
          const rank = Math.floor(index / 8)
          const square = `${String.fromCharCode(97 + file)}${rank + 1}` as Square
          const light = (file + rank) % 2 === 1
          const isSelected = selected === square
          const isLegal = legalTargets.has(square)
          const isPrevious = lastMove?.slice(0, 2) === square || lastMove?.slice(2, 4) === square
          const isCheck = checkedKing === square
          let color = light ? '#dccdaf' : '#65715b'
          if (isPrevious) color = light ? '#d4b975' : '#8a914f'
          if (isSelected) color = '#c89644'
          if (isCheck) color = '#b94842'
          return (
            <group key={square} position={[file - 3.5, 0.31, rank - 3.5]}>
              <mesh
                receiveShadow
                onClick={(event: ThreeEvent<MouseEvent>) => { event.stopPropagation(); choose(square) }}
              >
                <boxGeometry args={[0.98, 0.09, 0.98]} />
                <meshStandardMaterial color={color} roughness={0.62} metalness={0.04} />
              </mesh>
              {isLegal && (
                <mesh position={[0, 0.09, 0]} rotation={[-Math.PI / 2, 0, 0]}>
                  <ringGeometry args={[0.13, chess.get(square) ? 0.39 : 0.25, 28]} />
                  <meshBasicMaterial color="#e8aa3e" transparent opacity={0.9} depthWrite={false} />
                </mesh>
              )}
            </group>
          )
        })}
        {pieces.map((piece) => piece && (
          <ChessPiece
            key={`${piece.color}-${piece.type}-${piece.square}`}
            type={piece.type}
            color={piece.color}
            square={piece.square}
            lastMove={lastMove}
            animation={flyAnimation}
            onSelect={() => choose(piece.square)}
          />
        ))}
        <Fly animation={flyAnimation} lastMove={lastMove} color={seat.flyColor} />
      </group>
      <mesh position={[0, -0.305, 0]} rotation={[-Math.PI / 2, 0, 0]} receiveShadow><planeGeometry args={[200, 200]} /><meshStandardMaterial color="#ddd7cb" roughness={1} /></mesh>
      <ContactShadows position={[0, -0.3, 0]} opacity={0.35} scale={16} blur={2.4} far={5} frames={1} />
      <OrbitControls makeDefault enablePan={false} minDistance={12} maxDistance={23}
        minPolarAngle={0.45} maxPolarAngle={1.22}
        minAzimuthAngle={seat.cameraAzimuth - 0.45} maxAzimuthAngle={seat.cameraAzimuth + 0.45}
        target={[0, 0.7, 0]} />
    </>
  )
}

export function ChessScene(props: ChessSceneProps) {
  const seat = boardSeating(props.humanColor, props.flyColor)
  return (
    <Canvas key={seat.flyColor} shadows dpr={[1, 1.5]} camera={{ position: seat.camera, fov: 42 }} gl={{ antialias: true }}>
      <color attach="background" args={['#ddd7cb']} />
      <fog attach="fog" args={['#ddd7cb', 23, 50]} />
      <Board {...props} />
    </Canvas>
  )
}
