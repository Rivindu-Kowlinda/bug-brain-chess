import { Camera, CircleDot, WifiOff } from 'lucide-react'
import { Chess, Color, PieceSymbol } from 'chess.js'
import { FormEvent, useEffect, useMemo, useState } from 'react'
import type { FlyAnimation } from '../types'
import { ChessScene } from './ChessScene'
import type { GameSnapshot } from '../types'
import { GameOutcome } from './GameOutcome'

type BoardPanelProps = {
  fen: string
  initialFen?: string
  lastMove?: string | null
  animation?: FlyAnimation
  disabled?: boolean
  humanColor?: 'white' | 'black' | null
  flyColor?: string | null
  game?: GameSnapshot | null
  onNewGame: () => void
  onReplay: () => void
  live: boolean
  moves: Array<string | { uci?: string; san?: string }>
  onMove: (uci: string) => void
}

const pieceGlyphs: Record<Color, Record<PieceSymbol, string>> = {
  w: { p: '♙', n: '♘', b: '♗', r: '♖', q: '♕', k: '♔' },
  b: { p: '♟', n: '♞', b: '♝', r: '♜', q: '♛', k: '♚' },
}

const pieceNames: Record<PieceSymbol, string> = {
  p: 'pawn', n: 'knight', b: 'bishop', r: 'rook', q: 'queen', k: 'king',
}

function readChess(fen: string) {
  try { return new Chess(fen) } catch { return new Chess() }
}

function capturedPieces(moves: BoardPanelProps['moves'], initialFen?: string) {
  const chess = initialFen ? readChess(initialFen) : new Chess()
  const white: Array<{ color: Color; piece: PieceSymbol }> = []
  const black: Array<{ color: Color; piece: PieceSymbol }> = []
  moves.forEach((entry) => {
    const notation = typeof entry === 'string' ? entry : entry.uci ?? entry.san
    if (!notation) return
    try {
      const move = /^[a-h][1-8][a-h][1-8][qrbn]?$/.test(notation)
        ? chess.move({ from: notation.slice(0, 2), to: notation.slice(2, 4), promotion: notation[4] })
        : chess.move(notation)
      if (!move.captured) return
      const captured = { color: (move.color === 'w' ? 'b' : 'w') as Color, piece: move.captured }
      ;(move.color === 'w' ? white : black).push(captured)
    } catch {
      // A non-standard initial position cannot be reconstructed from move labels alone.
    }
  })
  return { white, black }
}

export function BoardPanel(props: BoardPanelProps) {
  const flyState = props.animation?.state ?? 'waiting'
  const chess = useMemo(() => readChess(props.fen), [props.fen])
  const legalMoves = useMemo(() => chess.moves({ verbose: true }).map((move) => ({
    uci: `${move.from}${move.to}${move.promotion ?? ''}`,
    label: `${move.san} · ${move.from}–${move.to}`,
  })), [chess])
  const captured = useMemo(() => capturedPieces(props.moves, props.initialFen), [props.moves, props.initialFen])
  const [keyboardMove, setKeyboardMove] = useState('')

  useEffect(() => setKeyboardMove(''), [props.fen])

  function submitMove(event: FormEvent) {
    event.preventDefault()
    if (!keyboardMove || props.disabled) return
    props.onMove(keyboardMove)
    setKeyboardMove('')
  }

  function capturedTray(color: 'white' | 'black', pieces: typeof captured.white) {
    return (
      <span className="captured-side">
        <small>{color} captured</small>
        <span aria-label={`${color} captured ${pieces.length ? pieces.map(({ piece }) => pieceNames[piece]).join(', ') : 'no pieces'}`}>
          {pieces.length ? pieces.map(({ color: pieceColor, piece }, index) => (
            <i key={`${pieceColor}-${piece}-${index}`} aria-hidden="true">{pieceGlyphs[pieceColor][piece]}</i>
          )) : '—'}
        </span>
      </span>
    )
  }

  return (
    <section className="stage-card board-card" aria-label="Three-dimensional chess board">
      <div className="stage-heading board-heading">
        <div>
          <span className="eyebrow">01 / The game</span>
          <h2>The board</h2>
        </div>
        <div className={`fly-state ${flyState}`}>
          <span className="pulse-dot" />
          {props.game?.status === 'complete' ? 'Game complete' : ({ idle: 'Ready to play', waiting: 'Watching the board', thinking: 'Thinking…', flying: 'On my way…', hovering: 'Reaching for a piece', selecting: 'Got it.', moving: 'Making a move', win: 'A win for the fly', loss: 'Learning from this one', draw: 'Game drawn' })[flyState]}
        </div>
      </div>
      {props.game && <GameOutcome game={props.game} onNewGame={props.onNewGame} onReplay={props.onReplay} />}
      <div className="board-canvas">
        <ChessScene
          fen={props.fen}
          lastMove={props.lastMove}
          flyAnimation={props.animation}
          disabled={props.disabled}
          humanColor={props.humanColor}
          flyColor={props.flyColor}
          onMove={props.onMove}
        />
        <div className="board-hint glass-strip">
          <span><Camera size={14} /> drag to tilt · fly’s side stays opposite</span>
          <span>{props.live ? <><CircleDot size={13} /> Live board</> : <><WifiOff size={13} /> Replay</>}</span>
        </div>
      </div>
      <div className="board-toolbar">
        <div className="captured-tray" aria-label="Captured pieces">
          {capturedTray('white', captured.white)}
          {capturedTray('black', captured.black)}
        </div>
        <form className="keyboard-move" onSubmit={submitMove}>
          <label htmlFor="keyboard-chess-move">Keyboard move</label>
          <select
            id="keyboard-chess-move"
            value={keyboardMove}
            onChange={(event) => setKeyboardMove(event.target.value)}
            disabled={props.disabled}
          >
            <option value="">{props.disabled ? 'Waiting for your turn' : 'Choose a legal move'}</option>
            {legalMoves.map((move) => <option value={move.uci} key={move.uci}>{move.label}</option>)}
          </select>
          <button type="submit" disabled={props.disabled || !keyboardMove}>Move</button>
        </form>
      </div>
    </section>
  )
}
