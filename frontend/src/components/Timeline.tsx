import { ChevronLeft, ChevronRight, Radio, RotateCcw } from 'lucide-react'
import type { TimelineFrame } from '../types'

type TimelineProps = {
  frames: TimelineFrame[]
  index: number | null
  onChange: (index: number | null) => void
}

export function Timeline({ frames, index, onChange }: TimelineProps) {
  const live = index === null
  const value = live
    ? Math.max(0, frames.length - 1)
    : Math.max(0, Math.min(index, Math.max(0, frames.length - 1)))
  return (
    <section className="timeline-card" aria-label="Synchronized replay timeline">
      <div className="timeline-topline">
        <div className="mini-heading"><RotateCcw size={15} /><span>Synchronized timeline</span></div>
        <button className={`live-button ${live ? 'active' : ''}`} onClick={() => onChange(null)} aria-pressed={live}>
          <Radio size={13} /> live
        </button>
      </div>
      <div className="timeline-controls">
        <button className="icon-button" disabled={!frames.length || value <= 0} onClick={() => onChange(Math.max(0, value - 1))} aria-label="Previous replay frame"><ChevronLeft size={17} /></button>
        <input
          type="range"
          min="0"
          max={Math.max(0, frames.length - 1)}
          value={value}
          disabled={!frames.length}
          onChange={(event) => onChange(Number(event.target.value))}
          aria-label="Replay frame"
        />
        <button className="icon-button" disabled={!frames.length || value >= frames.length - 1} onClick={() => onChange(Math.min(frames.length - 1, value + 1))} aria-label="Next replay frame"><ChevronRight size={17} /></button>
        <span className="frame-counter" aria-live="polite">{frames.length ? value + 1 : 0} / {frames.length}</span>
      </div>
      <div className="phase-track">
        {frames.slice(Math.max(0, value - 6), value + 1).map((frame, localIndex) => (
          <span className={localIndex === Math.min(6, value) ? 'current' : ''} key={`${frame.timestamp}-${localIndex}`}>
            {frame.phase ?? frame.san ?? frame.move ?? 'state'}
          </span>
        ))}
      </div>
    </section>
  )
}
