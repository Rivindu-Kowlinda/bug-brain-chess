/** Display-only pulses from changes in the signed rate model, NOT biological spikes. */
export const PULSE_SECONDS = 0.55

export function neuronPulse(delta: number, threshold: number) {
  const magnitude = Number.isFinite(delta) ? Math.abs(delta) : 0
  return {
    strength: magnitude > 0 && magnitude >= Math.max(0, threshold)
      ? Math.min(1, Math.sqrt(magnitude / 0.006)) : 0,
    decreasing: delta < 0,
  }
}

export function pulseEnvelope(age: number) {
  if (age < 0 || age >= PULSE_SECONDS) return 0
  return Math.exp(-age * 6) * (1 - age / PULSE_SECONDS)
}
