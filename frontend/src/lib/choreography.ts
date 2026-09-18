import type { FlyAnimation } from '../types'

export const BOARD_SURFACE = 0.355
export const PIECE_BASE_Y = BOARD_SURFACE + 0.0074
export const MOVE_DURATION_MS = 1100

export type PieceColor = 'white' | 'black'

export function boardSeating(humanColor?: PieceColor | null, flyColor?: string | null) {
  const color: PieceColor = flyColor === 'white' || flyColor === 'black'
    ? flyColor : humanColor === 'black' ? 'white' : 'black'
  const side = color === 'black' ? 1 : -1
  return {
    flyColor: color,
    home: [0, 2.2, side * 5.45] as [number, number, number],
    yaw: color === 'black' ? Math.PI : 0,
    camera: [side * 4.6, 10.8, -side * 13] as [number, number, number],
    cameraAzimuth: color === 'black' ? Math.PI : 0,
  }
}

export function smoothProgress(progress: number) {
  const value = Math.max(0, Math.min(1, progress))
  return value * value * (3 - 2 * value)
}

export function animationProgress(animation: FlyAnimation | undefined, now: number, fallbackStart: number) {
  const start = animation?.started_at ? Date.parse(animation.started_at) : fallbackStart
  const duration = animation?.duration_ms ?? MOVE_DURATION_MS
  return smoothProgress((now - start) / Math.max(1, duration))
}

export function pieceHeight(piece?: string) {
  return ({ p: 0.94, n: 1.24, b: 1.35, r: 0.95, q: 1.35, k: 1.54 } as Record<string, number>)[piece ?? 'p'] ?? 0.94
}

export function moveOrigin(square: string, type: string, lastMove?: string | null): string | null {
  if (!lastMove) return null
  if (lastMove.slice(2, 4) === square) return lastMove.slice(0, 2)
  // Castling moves two pieces. The rook follows the king's interval too.
  const rank = lastMove[1]
  if (type === 'r' && (rank === '1' || rank === '8')) {
    if (lastMove === `e${rank}g${rank}` && square === `f${rank}`) return `h${rank}`
    if (lastMove === `e${rank}c${rank}` && square === `d${rank}`) return `a${rank}`
  }
  return null
}

export function squareCoordinates(square?: string | null): [number, number] | null {
  if (!square || !/^[a-h][1-8]$/.test(square)) return null
  return [square.charCodeAt(0) - 100.5, Number(square[1]) - 4.5]
}
