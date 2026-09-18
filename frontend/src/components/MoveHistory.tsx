import { ListTree } from 'lucide-react'
import { useEffect, useRef } from 'react'

export function MoveHistory({ moves }: { moves: Array<string | { uci?: string; san?: string }> }) {
  const labels = moves.map((move) => typeof move === 'string' ? move : move.san ?? move.uci ?? '—')
  const list = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (list.current) list.current.scrollTop = list.current.scrollHeight
  }, [labels.length])

  return (
    <section className="history-card" aria-label="Move history">
      <div className="mini-heading"><ListTree size={15} /><span>Move history</span></div>
      <div className="move-list" ref={list} aria-live="polite">
        {Array.from({ length: Math.ceil(labels.length / 2) }, (_, index) => (
          <div className="move-pair" key={index}>
            <span>{index + 1}.</span>
            <strong>{labels[index * 2] ?? ''}</strong>
            <strong>{labels[index * 2 + 1] ?? ''}</strong>
          </div>
        ))}
        {!labels.length && <p>No moves yet.</p>}
      </div>
    </section>
  )
}
