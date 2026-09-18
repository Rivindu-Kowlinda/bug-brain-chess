import { Activity, BrainCircuit, Crosshair, Gauge, Sparkles } from 'lucide-react'
import type { CandidateMove, NeuralSnapshot } from '../types'

type DecisionPanelProps = {
  evaluation: number
  value: number
  confidence: number
  candidates: CandidateMove[]
  selectedMove?: string | null
  explanation?: string
  events?: string[]
  neural?: NeuralSnapshot
}

function evalLabel(value: number) {
  const pawns = value // The API contract is already in pawns, including mate-scale values.
  if (!Number.isFinite(pawns)) return '—'
  return `${pawns >= 0 ? '+' : ''}${pawns.toFixed(2)}`
}

export function DecisionPanel({
  evaluation,
  value,
  confidence,
  candidates,
  selectedMove,
  explanation,
  events,
  neural,
}: DecisionPanelProps) {
  const normalizedConfidence = Math.min(1, Math.max(0, confidence > 1 ? confidence / 100 : confidence))
  const displayedValue = Number.isFinite(value) ? Number(value).toFixed(3) : '—'
  return (
    <section className="decision-card" aria-label="Interpreted decision trace">
      <div className="decision-header">
        <div>
          <span className="eyebrow">03 / The decision</span>
          <h2>Why this move?</h2>
        </div>
        <div className="trace-warning">Interpreted decision trace</div>
      </div>

      <div className="metrics-grid">
        <div className="metric">
          <Gauge size={16} />
          <span>decision eval</span>
          <strong>{evalLabel(evaluation)}</strong>
        </div>
        <div className="metric">
          <BrainCircuit size={16} />
          <span>blended value</span>
          <strong>{displayedValue}</strong>
        </div>
        <div className="metric">
          <Crosshair size={16} />
          <span>confidence</span>
          <strong>{Math.round(Math.max(0, normalizedConfidence) * 100)}%</strong>
        </div>
        <div className="metric">
          <Activity size={16} />
          <span>neural mean</span>
          <strong>{neural?.summary?.mean?.toFixed(3) ?? '—'}</strong>
        </div>
      </div>

      <div className="candidate-section">
        <div className="section-label">Candidate moves <span>legal moves only</span></div>
        <div className="candidate-list">
          {candidates.length ? candidates.slice(0, 5).map((candidate, index) => {
            const probability = Math.min(1, Math.max(0, candidate.probability > 1 ? candidate.probability / 100 : candidate.probability))
            return (
              <div
                className={`candidate ${candidate.uci === selectedMove || candidate.san === selectedMove ? 'chosen' : ''}`}
                key={`${candidate.uci}-${index}`}
                aria-label={`${candidate.san || candidate.uci}, ${Math.round(probability * 100)} percent${candidate.uci === selectedMove || candidate.san === selectedMove ? ', selected' : ''}`}
              >
                <span className="rank">{String(index + 1).padStart(2, '0')}</span>
                <strong>{candidate.san || candidate.uci}</strong>
                <div className="probability-track"><i style={{ width: `${Math.max(2, probability * 100)}%` }} /></div>
                <span className="probability">{Math.round(probability * 100)}%</span>
              </div>
            )
            }) : <div className="empty-candidates">Make a move. The fly’s candidates will appear here.</div>}
        </div>
      </div>

      <div className="explanation-block">
        <Sparkles size={17} />
        <p>{explanation || 'The trace will summarize policy evidence, value estimate, and detected chess features after a Fly decision.'}</p>
      </div>

      {!!events?.length && (
        <div className="event-row">
          {events.map((event, index) => <span key={`${event}-${index}`}>{event}</span>)}
        </div>
      )}
      <p className="trace-footnote">An interpretation of model scores and chess features, not a claim about consciousness.</p>
    </section>
  )
}
