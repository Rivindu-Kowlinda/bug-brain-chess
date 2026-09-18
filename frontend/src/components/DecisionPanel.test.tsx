import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { DecisionPanel } from './DecisionPanel'

describe('DecisionPanel', () => {
  it('renders the actual masked policy candidates and trace disclaimer', () => {
    render(
      <DecisionPanel
        evaluation={0.18}
        value={0.11}
        confidence={0.42}
        candidates={[
          { uci: 'g1f3', san: 'Nf3', probability: 0.42 },
          { uci: 'd2d4', san: 'd4', probability: 0.31 },
        ]}
        selectedMove="g1f3"
        explanation="Nf3 develops a piece and supports castling."
        neural={{ step: 12, activity: [0.1, 0.8], biological: true, summary: { mean: 0.45 } }}
      />,
    )

    expect(screen.getByText('Nf3')).toBeInTheDocument()
    expect(screen.getAllByText('42%')).toHaveLength(2)
    expect(screen.getByText(/not a claim about consciousness/i)).toBeInTheDocument()
    expect(screen.getByText(/supports castling/i)).toBeInTheDocument()
  })
})
