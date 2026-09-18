import { create } from 'zustand'
import { api } from './lib/api'
import type { LiveConnection } from './lib/liveConnection'
import type {
  ConnectomeLayout,
  ConnectionState,
  GameMode,
  GameSnapshot,
  SavedGame,
  ServerEvent,
  SystemInfo,
  TimelineFrame,
} from './types'

type LabState = {
  system: SystemInfo | null
  layout: ConnectomeLayout | null
  game: GameSnapshot | null
  savedGames: SavedGame[]
  connection: ConnectionState
  booting: boolean
  busy: boolean
  error: string | null
  replayIndex: number | null
  socket: LiveConnection | null
  boot: () => Promise<void>
  start: (
    mode: GameMode,
    color: 'white' | 'black',
    difficulty: number,
    opponentRating?: number,
  ) => Promise<void>
  play: (uci: string) => Promise<void>
  resign: () => Promise<void>
  openGame: (id: string) => Promise<void>
  setReplayIndex: (index: number | null) => void
  connectLive: () => void
  clearError: () => void
}

const replayFrameRequests = new Set<string>()
let bootPromise: Promise<void> | null = null

function frameSequence(frame: TimelineFrame, fallback: number) {
  return frame.sequence ?? frame.index ?? fallback
}

function mergeTimelines(previous: TimelineFrame[] = [], incoming: TimelineFrame[] = []) {
  const frames = new Map<number, TimelineFrame>()
  previous.forEach((frame, index) => frames.set(frameSequence(frame, index), frame))
  incoming.forEach((frame, index) => {
    const sequence = frameSequence(frame, index)
    const existing = frames.get(sequence)
    frames.set(sequence, existing ? {
      ...existing,
      ...frame,
      neural: frame.neural ?? existing.neural,
      encoded_input: frame.encoded_input ?? existing.encoded_input,
    } : frame)
  })
  return [...frames.entries()]
    .sort(([left], [right]) => left - right)
    .map(([, frame]) => frame)
}

function mergeGame(previous: GameSnapshot | null, incoming: GameSnapshot): GameSnapshot {
  if (!previous || previous.game_id !== incoming.game_id) return incoming
  if ((incoming.sequence ?? 0) < (previous.sequence ?? 0)) return previous
  return {
    ...incoming,
    timeline: mergeTimelines(previous.timeline, incoming.timeline),
  }
}

function savedGameFromSnapshot(game: GameSnapshot): SavedGame {
  return {
    id: game.game_id,
    mode: game.mode,
    result: game.result,
    created_at: game.started_at ?? game.created_at,
    updated_at: game.completed_at ?? game.updated_at,
    move_count: game.move_history.length,
  }
}

function upsertSavedGame(savedGames: SavedGame[], game: GameSnapshot) {
  return [
    savedGameFromSnapshot(game),
    ...savedGames.filter((saved) => saved.id !== game.game_id),
  ]
}

function mergeEvent(game: GameSnapshot | null, event: ServerEvent): GameSnapshot | null {
  if (event.game) return mergeGame(game, event.game)
  if (event.snapshot) return mergeGame(game, event.snapshot)
  if (!game) return null
  if (event.frame) {
    const timeline = [...(game.timeline ?? [])]
    const index = event.frame.index ?? timeline.length
    timeline[index] = event.frame
    return {
      ...game,
      fen: event.frame.fen ?? game.fen,
      candidates: event.frame.candidates ?? game.candidates,
      value: event.frame.value ?? game.value,
      evaluation: event.frame.evaluation ?? event.frame.value ?? game.evaluation,
      neural: event.frame.neural ?? game.neural,
      fly_animation: event.frame.fly_animation ?? game.fly_animation,
      timeline,
    }
  }
  return {
    ...game,
    neural: event.neural ?? game.neural,
    fly_animation: event.fly_animation ?? game.fly_animation,
  }
}

export const useLabStore = create<LabState>((set, get) => ({
  system: null,
  layout: null,
  game: null,
  savedGames: [],
  connection: 'connecting',
  booting: true,
  busy: false,
  error: null,
  replayIndex: null,
  socket: null,

  boot: async () => {
    if (bootPromise) return bootPromise
    set({ booting: true, connection: 'connecting', error: null })
    bootPromise = (async () => {
      try {
        const [system, layout, savedGames] = await Promise.all([api.system(), api.connectome(), api.games()])
        set({ system, layout, savedGames, connection: 'live', booting: false })
      } catch (error) {
        set({
          error: error instanceof Error ? error.message : 'Backend unavailable',
          connection: 'offline',
          booting: false,
        })
      } finally {
        bootPromise = null
      }
    })()
    return bootPromise
  },

  start: async (mode, color, difficulty, opponentRating) => {
    set({ busy: true, error: null, replayIndex: null, connection: 'connecting' })
    get().socket?.close()
    set({ socket: null })
    try {
      const game = await api.createGame(mode, color, difficulty, opponentRating)
      set((state) => ({
        game,
        socket: null,
        savedGames: upsertSavedGame(state.savedGames, game),
        busy: false,
        connection: 'connecting',
      }))
      get().connectLive()
    } catch (error) {
      set({
        busy: false,
        socket: null,
        connection: 'live',
        error: error instanceof Error ? error.message : 'Could not start game',
      })
    }
  },

  play: async (uci) => {
    const game = get().game
    if (!game || get().busy) return
    set({ busy: true, error: null, replayIndex: null })
    try {
      const next = await api.move(game.game_id, uci)
      set((state) => {
        if (state.game?.game_id !== game.game_id) return state
        const merged = mergeGame(state.game, next)
        return {
          game: merged,
          savedGames: upsertSavedGame(state.savedGames, merged),
          busy: false,
        }
      })
    } catch (error) {
      if (get().game?.game_id !== game.game_id) return
      set({ busy: false, error: error instanceof Error ? error.message : 'Move rejected' })
      // A timeout does not mean the move failed. Fetch the authoritative state,
      // without sending the move again and potentially applying it twice.
      try {
        const recovered = await api.currentGame(game.game_id)
        set((state) => state.game?.game_id === game.game_id
          ? { game: mergeGame(state.game, recovered) } : state)
      } catch { /* The visible offline notice provides manual recovery. */ }
    }
  },

  resign: async () => {
    const game = get().game
    if (!game || get().busy) return
    set({ busy: true, error: null })
    try {
      const next = await api.resign(game.game_id)
      set((state) => {
        if (state.game?.game_id !== game.game_id) return state
        const merged = mergeGame(state.game, next)
        return {
          game: merged,
          savedGames: upsertSavedGame(state.savedGames, merged),
          busy: false,
        }
      })
    } catch (error) {
      set({ busy: false, error: error instanceof Error ? error.message : 'Could not resign' })
    }
  },

  openGame: async (id) => {
    set({ busy: true, error: null })
    get().socket?.close()
    set({ socket: null })
    try {
      const game = await api.game(id)
      const lastFrame = Math.max(0, (game.timeline?.length ?? 1) - 1)
      set((state) => ({
        game,
        socket: null,
        busy: false,
        connection: 'live',
        replayIndex: lastFrame,
        savedGames: upsertSavedGame(state.savedGames, game),
      }))
      get().setReplayIndex(lastFrame)
    } catch (error) {
      set({ busy: false, error: error instanceof Error ? error.message : 'Could not load replay' })
    }
  },

  setReplayIndex: (replayIndex) => {
    set({ replayIndex })
    if (replayIndex === null) {
      get().connectLive()
      return
    }
    const game = get().game
    const frame = game?.timeline?.[replayIndex]
    if (!game || !frame || frame.neural) return
    const sequence = frameSequence(frame, replayIndex)
    const requestKey = `${game.game_id}:${sequence}`
    if (replayFrameRequests.has(requestKey)) return
    replayFrameRequests.add(requestKey)
    void api.timelineFrame(game.game_id, sequence).then((exactFrame) => {
      set((state) => {
        if (state.game?.game_id !== game.game_id) return state
        return {
          game: {
            ...state.game,
            timeline: state.game.timeline?.map((item, index) =>
              frameSequence(item, index) === sequence
                ? { ...item, ...exactFrame, neural: exactFrame.neural ?? item.neural }
                : item,
            ),
          },
        }
      })
    }).catch((error) => {
      replayFrameRequests.delete(requestKey)
      set({ error: error instanceof Error ? error.message : 'Could not restore replay frame' })
    })
  },
  connectLive: () => {
    const game = get().game
    if (!game || (get().socket && get().socket!.readyState < 2)) return
    get().socket?.close()
    let connectedBefore = false
    const resume = () => {
      if (get().game?.game_id !== game.game_id || get().game?.status !== 'active') return
      set({ busy: true })
      void api.resume(game.game_id).then((next) => set((state) => {
        if (state.game?.game_id !== game.game_id) return state
        return { game: mergeGame(state.game, next), busy: false }
      })).catch((error) => {
        if (get().game?.game_id === game.game_id) set({
          busy: false, error: error instanceof Error ? error.message : 'Could not resume game',
        })
      })
    }
    let socket: LiveConnection
    socket = api.websocket(game.game_id, (event) => set((state) => {
      if (state.socket !== socket || state.game?.game_id !== game.game_id) return state
      const next = mergeEvent(state.game, event)
      return {
        game: next,
        savedGames: next ? upsertSavedGame(state.savedGames, next) : state.savedGames,
        error: event.error ?? state.error,
      }
    }), (live) => {
      if (get().socket !== socket) return
      set({ connection: live ? 'live' : 'offline' })
      if (live) {
        if (connectedBefore && get().replayIndex === null) resume()
        connectedBefore = true
      }
    })
    set({ socket, connection: 'connecting' })
    resume()
  },
  clearError: () => set({ error: null }),
}))
