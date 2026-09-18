import { Bug, CircleDot, Database, Flag, History, Menu, Plus, RotateCcw, WifiOff, X } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { BrainPanel } from './components/BrainPanel'
import { BoardPanel } from './components/BoardPanel'
import { DecisionPanel } from './components/DecisionPanel'
import { MoveHistory } from './components/MoveHistory'
import { StartPanel } from './components/StartPanel'
import { Timeline } from './components/Timeline'
import { useLabStore } from './store'
import type { FlyAnimation, GameSnapshot, NeuralSnapshot, TimelineFrame } from './types'
import './styles.css'

const initialFen = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'

function flyRating(value: GameSnapshot['fly_elo']) {
  if (typeof value === 'number') return { rating: value, provisional: true, games_played: 0 }
  if (value && typeof value === 'object' && 'rating' in value) return value as { rating: number; provisional: boolean; games_played: number }
  return { rating: 1200, provisional: true, games_played: 0 }
}

type ReplayContext = {
  frame: TimelineFrame
  neural?: NeuralSnapshot
  animation?: FlyAnimation
  candidates: GameSnapshot['candidates']
  value: number
  evaluation: number
  confidence: number
  selectedMove?: string | null
  explanation?: string
  events?: string[]
  lastMove?: string | null
  moves: string[]
}

export default function App() {
  const {
    system, layout, game, savedGames, connection, booting, busy, error, replayIndex,
    boot, start, play, resign, openGame, setReplayIndex, connectLive, clearError,
  } = useLabStore()
  const [showLaunch, setShowLaunch] = useState(true)
  const [showHistory, setShowHistory] = useState(false)
  const [showMobileMenu, setShowMobileMenu] = useState(false)

  useEffect(() => { void boot() }, [boot])
  useEffect(() => {
    function closeMenus(event: KeyboardEvent) {
      if (event.key !== 'Escape') return
      setShowMobileMenu(false)
      setShowHistory(false)
    }
    window.addEventListener('keydown', closeMenus)
    return () => window.removeEventListener('keydown', closeMenus)
  }, [])

  const replayContext = useMemo<ReplayContext | null>(() => {
    if (replayIndex === null || !game?.timeline?.length) return null
    const end = Math.max(0, Math.min(replayIndex, game.timeline.length - 1))
    const frame = game.timeline[end]
    const context: ReplayContext = {
      frame,
      candidates: [],
      value: 0,
      evaluation: 0,
      confidence: 0,
      moves: [],
    }
    game.timeline.slice(0, end + 1).forEach((item) => {
      if (item.neural) context.neural = item.neural
      if (item.fly_animation) context.animation = item.fly_animation
      if (item.candidates) context.candidates = item.candidates
      if (item.value !== undefined) context.value = item.value
      if (item.evaluation !== undefined) context.evaluation = item.evaluation
      if (item.confidence !== undefined) context.confidence = item.confidence
      if (item.selected_move) context.selectedMove = item.selected_move
      if (item.explanation) context.explanation = item.explanation
      if (item.events) context.events = item.events
      if (item.phase === 'move' && item.move) {
        context.lastMove = item.move
        context.moves.push(item.san ?? item.move)
      }
    })
    return context
  }, [game?.timeline, replayIndex])
  const isLive = replayIndex === null
  const fen = replayContext?.frame.fen ?? game?.fen ?? initialFen
  const neural = isLive ? game?.neural : replayContext?.neural
  const animation: FlyAnimation = {
    ...((isLive ? game?.fly_animation : replayContext?.animation)
      ?? { state: game?.status === 'thinking' ? 'thinking' : 'waiting' }),
    replay: !isLive,
  }
  const candidates = isLive ? game?.candidates ?? [] : replayContext?.candidates ?? []
  const value = isLive ? game?.value ?? 0 : replayContext?.value ?? 0
  const evaluation = isLive ? game?.evaluation ?? value : replayContext?.evaluation ?? value
  const confidence = isLive
    ? game?.confidence ?? candidates[0]?.probability ?? 0
    : replayContext?.confidence ?? candidates[0]?.probability ?? 0
  const selectedMove = isLive ? game?.selected_move : replayContext?.selectedMove
  const explanation = isLive ? game?.explanation : replayContext?.explanation
  const lastMove = isLive ? game?.last_move : replayContext?.lastMove
  const events = isLive ? game?.tactical_events : replayContext?.events
  const rating = flyRating(game?.fly_elo)
  const moveHistory = isLive ? game?.move_history ?? [] : replayContext?.moves ?? []
  const canPlay = !!game
    && isLive
    && game.status === 'active'
    && !!game.human_color
    && game.turn === game.human_color
    && !busy

  async function launch(
    mode: Parameters<typeof start>[0],
    color: 'white' | 'black',
    difficulty: number,
    opponentRating?: number,
  ) {
    await start(mode, color, difficulty, opponentRating)
    if (!useLabStore.getState().error) setShowLaunch(false)
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark"><Bug size={24} strokeWidth={1.5} /></div>
          <div><strong>bugbrain<span className="brand-period">.</span></strong><span>A different kind of chess.</span></div>
        </div>
        <div className="topbar-center">
          <div className="dataset-badge"><Database size={13} /> {system?.dataset ?? 'male-cns:v1.0'}</div>
          <div className={`connection ${connection}`} role="status" aria-live="polite">
            {connection === 'offline' ? <WifiOff size={13} /> : <CircleDot size={13} />}
            {connection}
          </div>
        </div>
        <nav aria-label="Application actions">
          <button onClick={() => setShowHistory((value) => !value)} aria-expanded={showHistory}><History size={16} /> Games</button>
          <button className="new-game-button" onClick={() => setShowLaunch(true)}><Plus size={16} /> New game</button>
          <button
            className="mobile-menu"
            onClick={() => setShowMobileMenu((value) => !value)}
            aria-label="Open application menu"
            aria-expanded={showMobileMenu}
            aria-controls="mobile-actions"
          ><Menu size={18} /></button>
          {showMobileMenu && (
            <div className="mobile-actions" id="mobile-actions">
              <button onClick={() => { setShowHistory(true); setShowMobileMenu(false) }}><History size={16} /> recordings</button>
              <button onClick={() => { setShowLaunch(true); setShowMobileMenu(false) }}><Plus size={16} /> new game</button>
            </div>
          )}
        </nav>
      </header>

      <main>
        <div className="page-heading">
          <div><span className="eyebrow">Chess, with a little curiosity</span><h1>{!isLive ? 'Back through the game.' : game?.status === 'complete' ? 'A game to learn from.' : 'Across the board.'}</h1></div>
          <p>A fruit fly. A chessboard.<br />And a real connectome between moves.</p>
        </div>
        <section className="status-ribbon" aria-label="Current game status" aria-live="polite">
          <div className="player-card human">
            <span>{game?.human_color ? 'Your seat' : 'Opponent'}</span>
            <strong>{game?.human_color ? `human · ${game.human_color}` : game?.opponent ?? game?.engine_label ?? 'waiting'}</strong>
            <small>
              {game?.opponent_elo
                ? game.rated
                  ? `${game.opponent_elo} Elo`
                  : `${game.opponent_elo} user-supplied · unrated`
                : 'unrated session'}
            </small>
          </div>
          <div className="turn-indicator">
            <span>{game?.status ?? 'laboratory ready'}</span>
            <strong>{game?.status === 'complete'
              ? game.result === '1/2-1/2' ? 'Draw · ½–½' : game.result === '1-0' ? 'White wins · 1–0' : 'Black wins · 0–1'
              : game ? `${game.turn} to move` : 'choose a game'}</strong>
          </div>
          <div className="player-card fly">
            <span>The fly{game?.fly_color && game.fly_color !== 'both' ? ` · ${game.fly_color}` : ''}</span>
            <strong>{Math.round(rating.rating)} Elo <i>{rating.provisional ? 'P' : ''}</i></strong>
            <small>{rating.games_played} rated games</small>
          </div>
        </section>
        {game && connection !== 'live' && <div className="connection-notice" role="status">
          Live connection interrupted. Reconnecting to the saved game…
          <button onClick={connectLive}>Reconnect now</button>
        </div>}
        {game?.training?.status && <div className="learning-notice" role="status">
          {game.training.status === 'deferred'
            ? 'Game saved. Learning is queued until the other open Fly games are finished; open them from Games to resume or resign.'
            : game.training.status === 'completed'
              ? `Game saved. The interface completed ${game.training.steps ?? 0} learning steps and saved a checkpoint.`
              : game.training.status === 'failed'
                ? `Game saved, but learning failed: ${game.training.error ?? 'check the server logs'}`
                : 'Game and neural replay saved.'}
        </div>}

        <div className="workspace-grid">
          <div className="play-column">
          <BoardPanel
            fen={fen}
            lastMove={lastMove}
            animation={animation}
            disabled={!canPlay}
            humanColor={game?.human_color}
            flyColor={game?.fly_color}
            game={game}
            onNewGame={() => setShowLaunch(true)}
            onReplay={() => setReplayIndex(0)}
            live={isLive}
            moves={moveHistory}
            initialFen={game?.initial_fen}
            onMove={(uci) => void play(uci)}
          />
          <div className="match-bottom">
            <MoveHistory moves={moveHistory} />
            <div className="replay-column">
              <Timeline frames={game?.timeline ?? []} index={replayIndex} onChange={setReplayIndex} />
              <div className="game-actions">
                <button disabled={!game || game.status !== 'active' || busy || !isLive} onClick={() => void resign()}><Flag size={15} /> Resign game</button>
                <button disabled={!game?.timeline?.length} onClick={() => setReplayIndex(replayIndex === null ? 0 : null)}><RotateCcw size={15} /> {isLive ? 'Watch replay' : 'Return to game'}</button>
              </div>
            </div>
          </div>
          </div>
          <aside className="analysis-column">
          <BrainPanel layout={layout} neural={neural}
            thinking={isLive ? animation.state === 'thinking' : replayContext?.frame.phase === 'thinking'}
            replay={!isLive} eventKey={`${game?.game_id ?? ''}:${replayIndex ?? 'live'}`} />
          <DecisionPanel
            evaluation={evaluation}
            value={value}
            confidence={confidence}
            candidates={candidates}
            selectedMove={selectedMove}
            explanation={explanation}
            events={events}
            neural={neural}
          />
          </aside>
        </div>
        <footer className="page-footer"><span>Built around MaleCNS v1.0</span><span>Real topology · engineered chess interfaces</span></footer>
      </main>

      {(showLaunch || !game) && (
        <StartPanel
          system={system}
          savedGames={savedGames}
          busy={busy || booting}
          onStart={(mode, color, difficulty, opponentRating) => {
            void launch(mode, color, difficulty, opponentRating)
          }}
          onReplay={(id) => { void openGame(id); setShowLaunch(false) }}
          onRetry={() => void boot()}
          onClose={game ? () => setShowLaunch(false) : undefined}
        />
      )}

      {showHistory && (
        <aside className="recordings-drawer" role="dialog" aria-modal="true" aria-labelledby="recordings-title">
          <div className="drawer-heading"><div><span className="eyebrow">Persistent lab book</span><h2 id="recordings-title">Recordings</h2></div><button className="icon-button" onClick={() => setShowHistory(false)} aria-label="Close recordings"><X size={17} /></button></div>
          {savedGames.length ? savedGames.map((saved) => (
            <button className="recording-row" key={saved.id} onClick={() => { void openGame(saved.id); setShowHistory(false); setShowLaunch(false) }}>
              <span><strong>{saved.mode.replaceAll('_', ' ')}</strong><small>{saved.created_at ? new Date(saved.created_at).toLocaleString() : saved.id}</small></span>
              <span><strong>{saved.result ?? 'active'}</strong><small>{saved.move_count ?? 0} ply</small></span>
            </button>
          )) : <p className="drawer-empty">Completed and active games will appear here with their synchronized traces.</p>}
        </aside>
      )}

      {error && (
        <div className="error-toast" role="alert">
          <div><strong>System notice</strong><span>{error}</span></div>
          <button onClick={clearError} aria-label="Dismiss system notice"><X size={16} /></button>
        </div>
      )}
    </div>
  )
}
