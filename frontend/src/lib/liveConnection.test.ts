import { afterEach, describe, expect, it, vi } from 'vitest'
import { openLiveConnection } from './liveConnection'

class MockSocket {
  static instances: MockSocket[] = []
  readyState = 0
  onopen: (() => void) | null = null
  onclose: (() => void) | null = null
  onerror: (() => void) | null = null
  onmessage: ((event: MessageEvent<string>) => void) | null = null
  send = vi.fn()
  constructor() { MockSocket.instances.push(this) }
  close() { this.readyState = 3; this.onclose?.() }
  open() { this.readyState = 1; this.onopen?.() }
}

afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); MockSocket.instances = [] })

describe('live recovery', () => {
  it('reconnects a lost transport but never resubmits a move', () => {
    vi.useFakeTimers()
    vi.stubGlobal('WebSocket', MockSocket)
    const state = vi.fn()
    const connection = openLiveConnection('ws://localhost/test', vi.fn(), state)
    MockSocket.instances[0].open()
    MockSocket.instances[0].close()
    vi.advanceTimersByTime(750)
    expect(MockSocket.instances).toHaveLength(2)
    MockSocket.instances[1].open()
    expect(state.mock.calls.map(([live]) => live)).toEqual([true, false, true])
    expect(MockSocket.instances[1].send).not.toHaveBeenCalled()
    connection.close()
    vi.advanceTimersByTime(60000)
    expect(MockSocket.instances).toHaveLength(2)
  })
  it('cleans up pending retries when changing games', () => {
    vi.useFakeTimers()
    vi.stubGlobal('WebSocket', MockSocket)
    const connection = openLiveConnection('ws://localhost/test', vi.fn(), vi.fn())
    MockSocket.instances[0].close()
    connection.close()
    vi.advanceTimersByTime(9000)
    expect(MockSocket.instances).toHaveLength(1)
  })
})
