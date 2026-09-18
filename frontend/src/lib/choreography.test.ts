import { describe, expect, it } from 'vitest'
import { animationProgress, BOARD_SURFACE, moveOrigin, PIECE_BASE_Y, smoothProgress, squareCoordinates } from './choreography'

describe('board choreography', () => {
  it('settles exactly on the tile after the bounded move interval', () => {
    expect(PIECE_BASE_Y - 0.01 * 0.74).toBeCloseTo(BOARD_SURFACE, 10)
    expect(smoothProgress(-1)).toBe(0)
    expect(smoothProgress(0.5)).toBe(0.5)
    expect(smoothProgress(2)).toBe(1)
  })
  it('gives the fly and piece a shared timestamped progress', () => {
    const animation = { state: 'moving' as const, started_at: '2026-09-15T00:00:00Z', duration_ms: 1100 }
    const start = Date.parse(animation.started_at)
    expect(animationProgress(animation, start + 550, 0)).toBe(0.5)
    expect(animationProgress(animation, start + 5000, 0)).toBe(1)
  })
  it('maps legal source and destination squares consistently', () => {
    expect(squareCoordinates('a1')).toEqual([-3.5, -3.5])
    expect(squareCoordinates('h8')).toEqual([3.5, 3.5])
    expect(squareCoordinates('x9')).toBeNull()
  })
  it('animates both king and rook when castling', () => {
    expect(moveOrigin('g1', 'k', 'e1g1')).toBe('e1')
    expect(moveOrigin('f1', 'r', 'e1g1')).toBe('h1')
    expect(moveOrigin('d8', 'r', 'e8c8')).toBe('a8')
    expect(moveOrigin('f1', 'b', 'e1g1')).toBeNull()
    expect(moveOrigin('a1', 'r', 'e1g1')).toBeNull()
  })
})
