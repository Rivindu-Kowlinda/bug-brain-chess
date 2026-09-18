import { Bot, BrainCircuit, ChevronRight, Play, RotateCcw, Swords, UserRound, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import type { GameMode, SavedGame, SystemInfo } from '../types'

type StartPanelProps = {
  system: SystemInfo | null
  savedGames: SavedGame[]
  busy: boolean
  onStart: (
    mode: GameMode,
    color: 'white' | 'black',
    difficulty: number,
    opponentRating?: number,
  ) => void
  onReplay: (id: string) => void
  onRetry: () => void
  onClose?: () => void
}

const modes: Array<{ id: GameMode; name: string; description: string; icon: typeof Bot }> = [
  { id: 'human_vs_fly', name: 'Play the Fly', description: 'Your moves, its nervous system. Watch each decision unfold.', icon: BrainCircuit },
  { id: 'human_vs_computer', name: 'Play the Engine', description: 'A familiar challenge from Stockfish. Choose your level.', icon: Bot },
  { id: 'fly_vs_engine', name: 'Fly vs Engine', description: 'Pull up a chair and watch the fly take on the engine.', icon: Swords },
  { id: 'fly_self_play', name: 'Fly Self-play', description: 'Two sides of the same brain. An unrated observation game.', icon: UserRound },
]

export function StartPanel({ system, savedGames, busy, onStart, onReplay, onRetry, onClose }: StartPanelProps) {
  const [mode, setMode] = useState<GameMode>('human_vs_fly')
  const [color, setColor] = useState<'white' | 'black'>('white')
  const [difficulty, setDifficulty] = useState(8)
  const [opponentRating, setOpponentRating] = useState(1200)
  const dialog = useRef<HTMLDivElement>(null)

  useEffect(() => dialog.current?.focus(), [])

  useEffect(() => {
    if (!onClose) return
    function close(event: KeyboardEvent) {
      if (event.key === 'Escape') onClose?.()
    }
    window.addEventListener('keydown', close)
    return () => window.removeEventListener('keydown', close)
  }, [onClose])

  return (
    <div
      className="welcome-overlay"
      role="dialog"
      aria-modal="true"
      aria-labelledby="launch-title"
      tabIndex={-1}
      ref={dialog}
    >
      <div className="welcome-card">
        <div className="welcome-copy">
          <span className="eyebrow">A seat at the table</span>
          <h1 id="launch-title">Meet your<br /> tiny opponent.</h1>
          <p>
            Make a move and follow it through a fruit fly’s connectome. The fly thinks, reaches for a piece, and makes its reply.
          </p>
          <div className="system-proof">
            <span className={`proof-light ${system?.biological_connectome ? 'ready' : ''}`} />
            <div>
              <strong>{system?.biological_connectome ? 'MaleCNS v1.0 loaded' : 'Connectome not yet verified'}</strong>
              <small>{system ? `${system.runtime_nodes.toLocaleString()} runtime neurons · ${system.runtime_edges.toLocaleString()} directed edges · ${system.device}` : 'Waiting for backend status'}</small>
              {system && <small>computer backend · {system.computer_backend ?? (system.stockfish_available ? 'stockfish' : 'bootstrap fallback')}</small>}
              {system && <small>interface · {system.checkpoint_loaded ? 'validated checkpoint loaded' : 'deterministic seeded weights'}</small>}
            </div>
          </div>
        </div>

        <div className="launch-panel">
          {onClose && <button className="icon-button launch-close" onClick={onClose} aria-label="Close new trial dialog"><X size={16} /></button>}
          <div className="mode-grid">
            {modes.map((item) => {
              const Icon = item.icon
              return (
                <button
                  key={item.id}
                  className={`mode-option ${mode === item.id ? 'selected' : ''}`}
                  onClick={() => setMode(item.id)}
                  aria-pressed={mode === item.id}
                >
                  <Icon size={20} />
                  <span><strong>{item.name}</strong><small>{item.description}</small></span>
                  <i aria-hidden="true" />
                </button>
              )
            })}
          </div>
          <div className="launch-settings">
            <label>
              <span>Human side</span>
              <select disabled={!mode.startsWith('human_')} value={color} onChange={(event) => setColor(event.target.value as 'white' | 'black')}>
                <option value="white">White</option>
                <option value="black">Black</option>
              </select>
            </label>
            <label>
              <span>Engine level · {difficulty}</span>
              <input type="range" min="1" max="20" value={difficulty} disabled={!['human_vs_computer', 'fly_vs_engine'].includes(mode)} onChange={(event) => setDifficulty(Number(event.target.value))} />
            </label>
            <label>
              <span>Human rating · self-reported</span>
              <input
                type="number"
                min="100"
                max="4000"
                step="25"
                value={opponentRating}
                disabled={mode !== 'human_vs_fly'}
                onChange={(event) => setOpponentRating(Number(event.target.value))}
                onBlur={() => setOpponentRating(Math.max(100, Math.min(4000, opponentRating || 1200)))}
              />
            </label>
          </div>
          <button
            className="primary-action"
            disabled={busy}
            onClick={() => system
              ? onStart(
                mode,
                color,
                difficulty,
                mode === 'human_vs_fly' ? opponentRating : undefined,
              )
              : onRetry()}
          >
            {system ? <Play size={17} fill="currentColor" /> : <RotateCcw size={17} />}
            {busy ? 'Setting the board…' : system ? 'Let’s play' : 'Retry connection'}
            {system && <ChevronRight size={17} />}
          </button>
        </div>
      </div>

      {!!savedGames.length && (
        <div className="recent-games">
          <span className="section-label">Recent recordings</span>
          <div>
            {savedGames.slice(0, 4).map((game) => (
              <button key={game.id} onClick={() => onReplay(game.id)} disabled={busy}>
                <span>{game.mode.replaceAll('_', ' ')}</span>
                <strong>{game.result ?? 'in progress'}</strong>
                <small>{game.move_count ?? 0} ply</small>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
