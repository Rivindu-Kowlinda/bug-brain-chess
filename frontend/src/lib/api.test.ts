import { afterEach, describe, expect, it, vi } from 'vitest'
import { api } from './api'

function json(value: unknown) {
  return new Response(JSON.stringify(value), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
  })
}

afterEach(() => vi.unstubAllGlobals())

describe('API boundary normalization', () => {
  it('normalizes streamed neural steps without inventing a persisted timeline frame', () => {
    class MockWebSocket {
      static latest: MockWebSocket
      onopen: (() => void) | null = null
      onclose: (() => void) | null = null
      onerror: (() => void) | null = null
      onmessage: ((event: MessageEvent<string>) => void) | null = null

      constructor(public url: string) {
        MockWebSocket.latest = this
      }

      close() {}
    }
    vi.stubGlobal('WebSocket', MockWebSocket)
    const onEvent = vi.fn()

    api.websocket('game/id', onEvent, vi.fn())
    MockWebSocket.latest.onmessage?.(new MessageEvent('message', { data: JSON.stringify({
      type: 'neural_step',
      frame: {
        step: 9,
        activity: [0.1, 0.8],
        delta: [0.01, 0.2],
        summary: { mean: 0.45, active_neurons: 1 },
        exact: true,
        source: 'policy connectome state',
      },
    }) }))

    expect(MockWebSocket.latest.url).toContain('/ws/games/game%2Fid')
    expect(onEvent).toHaveBeenCalledWith(expect.objectContaining({
      type: 'neural_step',
      frame: undefined,
      neural: expect.objectContaining({ step: 9, activity: [0.1, 0.8], exact: true }),
    }))
  })

  it('pages summary frames until the timeline tail is exhausted', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/api/games/game-1')) {
        return json({
          id: 'game-1', mode: 'self_play', status: 'completed', turn: 'white', fen: 'fen',
          move_history: [], candidates: [], value: 0, evaluation: 0, confidence: 0,
        })
      }
      if (url.includes('after=-1')) return json({ frames: [{ sequence: 0, timestamp: 'a', fen: 'a' }], next_after: 0, page_limit: 1 })
      if (url.includes('after=0')) return json({ frames: [{ sequence: 1, timestamp: 'b', fen: 'b' }], next_after: 1, page_limit: 1 })
      return json({ frames: [], next_after: 1, page_limit: 1 })
    })
    vi.stubGlobal('fetch', fetchMock)

    const game = await api.game('game-1')

    expect(game.mode).toBe('fly_self_play')
    expect(game.status).toBe('complete')
    expect(game.timeline?.map((frame) => frame.sequence)).toEqual([0, 1])
    expect(fetchMock).toHaveBeenCalledTimes(4)
  })

  it('maps persisted list metadata and sampled neuron source indices', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/api/games')) return json([{ id: 'g', mode: 'self_play', started_at: 'now', moves: 17 }])
      return json({
        dataset: 'male-cns:v1.0', biological: true, total_nodes: 42, total_edges: 9,
        nodes: [{ index: 37, node_id: 720, position: [1, 2, 3], region: 'brain' }],
        edges: [], sampled: true,
      })
    })
    vi.stubGlobal('fetch', fetchMock)

    await expect(api.games()).resolves.toEqual([expect.objectContaining({
      id: 'g', mode: 'fly_self_play', created_at: 'now', move_count: 17,
    })])
    await expect(api.connectome()).resolves.toEqual(expect.objectContaining({
      node_count: 42,
      nodes: [expect.objectContaining({ id: '720', source_index: 37 })],
    }))
  })
})
