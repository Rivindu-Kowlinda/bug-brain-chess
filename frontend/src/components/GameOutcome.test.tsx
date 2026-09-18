import { render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import type { GameSnapshot } from '../types'
import { GameOutcome } from './GameOutcome'

describe('game outcome', () => {
  it('makes the reported repetition draw explicit rather than looking stalled', () => {
    const game = { status: 'complete', result: '1/2-1/2', termination_reason: 'threefold_repetition' } as GameSnapshot
    render(<GameOutcome game={game} onNewGame={vi.fn()} onReplay={vi.fn()} />)
    expect(screen.getByText('Draw · ½–½')).toBeInTheDocument()
    expect(screen.getByText(/Threefold repetition was claimable/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'New game' })).toBeEnabled()
  })
})
