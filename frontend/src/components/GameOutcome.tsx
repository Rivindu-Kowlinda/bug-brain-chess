import type { GameSnapshot } from '../types'

const reasons: Record<string, string> = {
  threefold_repetition: 'Threefold repetition was claimable, so the game was recorded as a draw.',
  fivefold_repetition: 'The same position occurred five times.',
  fifty_moves: 'A fifty-move draw was claimable.',
  seventyfive_moves: 'Seventy-five moves without a pawn move or capture.',
  stalemate: 'Stalemate: the side to move has no legal moves and is not in check.',
  insufficient_material: 'Neither side has sufficient material to checkmate.',
  checkmate: 'Checkmate. The king has no legal escape.',
  resignation: 'The game ended by resignation.',
  ply_limit: 'The configured move limit was reached.',
}

export function GameOutcome({ game, onNewGame, onReplay }: {
  game: GameSnapshot; onNewGame: () => void; onReplay: () => void
}) {
  if (game.status !== 'complete') return null
  const title = game.result === '1/2-1/2' ? 'Draw · ½–½' : game.result === '1-0' ? 'White wins · 1–0' : 'Black wins · 0–1'
  return <section className="game-outcome" aria-label="Game result" role="status">
    <div><strong>{title}</strong><p>{reasons[game.termination_reason ?? ''] ?? 'This game is complete. Its moves and neural activity have been saved.'}</p></div>
    <div className="outcome-actions"><button onClick={onReplay}>Review game</button><button onClick={onNewGame}>New game</button></div>
  </section>
}
