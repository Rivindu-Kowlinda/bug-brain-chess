import { describe, expect, it } from 'vitest'
import { neuronPulse, pulseEnvelope, PULSE_SECONDS } from './neuralDisplay'
import { boardSeating } from './choreography'

describe('honest neural display', () => {
  it('never pulses for unchanged, non-finite, or filtered states', () => {
    expect(neuronPulse(0, .002).strength).toBe(0)
    expect(neuronPulse(.001, .002).strength).toBe(0)
    expect(neuronPulse(Number.NaN, .002).strength).toBe(0)
    expect(neuronPulse(0, 0).strength).toBe(0)
  })
  it('shows the direction of actual change, not the sign of a stored rate', () => {
    expect(neuronPulse(.006, .002).strength).toBeGreaterThan(.4)
    expect(neuronPulse(-.006, .002).decreasing).toBe(true)
    expect(neuronPulse(.04, .002).strength).toBe(1)
  })
  it('always extinguishes, including when no next model event arrives', () => {
    expect(pulseEnvelope(0)).toBe(1)
    expect(pulseEnvelope(.2)).toBeLessThan(.2)
    expect(pulseEnvelope(PULSE_SECONDS)).toBe(0)
    expect(pulseEnvelope(1000)).toBe(0)
  })
})

describe('fly sits opposite the viewer', () => {
  it.each(['white', 'black'] as const)('keeps the %s fly behind its own rank', (color) => {
    const seat = boardSeating(null, color)
    expect(Math.abs(seat.home[2])).toBeGreaterThan(4.6)
    expect(Math.sign(seat.home[2])).toBe(-Math.sign(seat.camera[2]))
    expect(Math.sign(Math.cos(seat.yaw))).toBe(Math.sign(seat.camera[2]))
  })
  it('puts a White fly at the far side in engine-observer mode', () => {
    expect(boardSeating(null, 'white').camera[2]).toBeGreaterThan(0)
    expect(boardSeating('white').flyColor).toBe('black')
    expect(boardSeating('black').flyColor).toBe('white')
  })
})
