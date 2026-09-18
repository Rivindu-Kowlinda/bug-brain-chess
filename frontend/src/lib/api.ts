import type {
  ConnectomeLayout,
  GameMode,
  GameSnapshot,
  SavedGame,
  ServerEvent,
  SystemInfo,
} from '../types'
import { openLiveConnection } from './liveConnection'

const jsonHeaders = { 'Content-Type': 'application/json' }

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, { ...init, signal: init?.signal ?? AbortSignal.timeout(45000) })
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`
    try {
      const body = await response.json()
      detail = body.detail ?? body.message ?? detail
    } catch {
      // Keep the HTTP status when the body is not JSON.
    }
    throw new Error(detail)
  }
  return response.json() as Promise<T>
}

function normalizeAnimation(value: unknown): GameSnapshot['fly_animation'] {
  if (!value || typeof value !== 'object') return undefined
  const animation = value as Record<string, unknown>
  return {
    state: String(animation.state ?? 'waiting').toLowerCase() as NonNullable<GameSnapshot['fly_animation']>['state'],
    source: typeof animation.source === 'string' ? animation.source : null,
    target: typeof animation.target === 'string' ? animation.target : null,
    progress: Number(animation.progress ?? 0),
    duration_ms: animation.duration_ms === undefined ? undefined : Number(animation.duration_ms),
    started_at: typeof animation.started_at === 'string' ? animation.started_at : undefined,
    piece_type: typeof animation.piece_type === 'string' ? animation.piece_type : undefined,
  }
}

function normalizeNeural(value: unknown) {
  if (!value || typeof value !== 'object') return undefined
  const neural = value as Record<string, unknown>
  const summary = (neural.summary ?? neural.neural_summary ?? {}) as Record<string, unknown>
  const activity = Array.isArray(neural.activity) ? neural.activity.map(Number) : []
  const absolute = activity.map(Math.abs)
  const fallbackMean = activity.length
    ? activity.reduce((total, sample) => total + sample, 0) / activity.length
    : 0
  const fallbackMaximum = activity.length ? Math.max(...activity) : 0
  const fallbackMinimum = activity.length ? Math.min(...activity) : 0
  const fallbackActive = absolute.filter((sample) => sample > 0.05).length
  return {
    step: Number(neural.step ?? neural.brain_step ?? 0),
    step_in_move: neural.step_in_move === undefined ? undefined : Number(neural.step_in_move),
    total_steps: neural.total_steps === undefined ? undefined : Number(neural.total_steps),
    activity,
    delta: Array.isArray(neural.delta) ? neural.delta.map(Number) : undefined,
    biological: neural.biological === false ? false : undefined,
    exact: neural.exact === true,
    source: typeof neural.source === 'string' ? neural.source : undefined,
    summary: {
      mean: Number(summary.mean ?? fallbackMean),
      mean_absolute: Number(
        summary.mean_absolute
          ?? (absolute.length ? absolute.reduce((total, sample) => total + sample, 0) / absolute.length : 0),
      ),
      peak: Number(summary.peak ?? summary.maximum ?? fallbackMaximum),
      maximum: Number(summary.maximum ?? fallbackMaximum),
      minimum: Number(summary.minimum ?? fallbackMinimum),
      active_count: Number(summary.active_count ?? summary.active_neurons ?? fallbackActive),
      active_fraction: summary.active_fraction === undefined ? undefined : Number(summary.active_fraction),
      propagation_ms: summary.propagation_ms === undefined ? undefined : Number(summary.propagation_ms),
      energy: summary.energy === undefined ? undefined : Number(summary.energy),
      delta_l2: summary.delta_l2 === undefined ? undefined : Number(summary.delta_l2),
    },
  }
}

function normalizeTimeline(raw: Record<string, unknown>) {
  const movePayload = raw.move && typeof raw.move === 'object'
    ? raw.move as Record<string, unknown>
    : undefined
  const activity = Array.isArray(raw.neural_activity) ? raw.neural_activity.map(Number) : []
  const timing = raw.timing && typeof raw.timing === 'object'
    ? raw.timing as Record<string, unknown>
    : undefined
  const replaySummary = raw.neural_summary && typeof raw.neural_summary === 'object'
    ? { ...(raw.neural_summary as Record<string, unknown>) }
    : {}
  if (replaySummary.propagation_ms === undefined && timing?.propagation_ms !== undefined) {
    replaySummary.propagation_ms = timing.propagation_ms
  }
  const neural = activity.length ? normalizeNeural({
    step: raw.brain_step ?? raw.sequence,
    step_in_move: raw.step_in_move,
    total_steps: raw.total_steps,
    activity,
    delta: raw.neural_delta,
    summary: replaySummary,
    source: 'exact state restored from the recorded decision timeline',
  }) : undefined
  return {
    ...(raw as unknown as NonNullable<GameSnapshot['timeline']>[number]),
    index: Number(raw.sequence ?? raw.index ?? 0),
    sequence: Number(raw.sequence ?? raw.index ?? 0),
    move: typeof raw.move_uci === 'string'
      ? raw.move_uci
      : typeof raw.move === 'string'
        ? raw.move
        : typeof movePayload?.uci === 'string' ? movePayload.uci : null,
    move_uci: typeof raw.move_uci === 'string'
      ? raw.move_uci
      : typeof movePayload?.uci === 'string' ? movePayload.uci : null,
    san: typeof raw.san === 'string'
      ? raw.san
      : typeof movePayload?.san === 'string' ? movePayload.san : null,
    ply: raw.ply === undefined && movePayload?.ply === undefined
      ? undefined
      : Number(raw.ply ?? movePayload?.ply),
    candidates: Array.isArray(raw.candidates) ? raw.candidates as GameSnapshot['candidates'] : undefined,
    selected_move: typeof raw.selected_move === 'string' ? raw.selected_move : null,
    value: raw.value === undefined ? undefined : Number(raw.value),
    evaluation: raw.evaluation === undefined && raw.evaluation_cp === undefined
      ? undefined
      : Number(raw.evaluation ?? Number(raw.evaluation_cp) / 100),
    confidence: raw.confidence === undefined ? undefined : Number(raw.confidence),
    explanation: typeof raw.explanation === 'string'
      ? raw.explanation
      : typeof raw.interpreted_decision_trace === 'string' ? raw.interpreted_decision_trace : undefined,
    events: Array.isArray(raw.events)
      ? raw.events.map(String)
      : Array.isArray(raw.tactical_events) ? raw.tactical_events.map(String) : undefined,
    neural,
    encoded_input: Array.isArray(raw.encoded_input) ? raw.encoded_input.map(Number) : undefined,
    fly_animation: normalizeAnimation(raw.fly_animation),
  }
}

type TimelinePage = {
  frames: Record<string, unknown>[]
  next_after?: number
  page_limit?: number
}

async function requestTimeline(id: string) {
  const encodedId = encodeURIComponent(id)
  const frames: Record<string, unknown>[] = []
  let after = -1
  for (let pageNumber = 0; pageNumber < 100; pageNumber += 1) {
    const page = await request<TimelinePage>(`/api/games/${encodedId}/timeline?after=${after}&limit=5000`)
    frames.push(...page.frames)
    if (!page.frames.length) break
    const nextAfter = Number(page.next_after ?? page.frames.at(-1)?.sequence ?? after)
    if (!Number.isFinite(nextAfter) || nextAfter <= after) break
    after = nextAfter
    if (page.frames.length < Number(page.page_limit ?? 5000)) break
  }
  return frames.map(normalizeTimeline)
}

function normalizeGame(raw: Record<string, unknown>): GameSnapshot {
  const id = String(raw.game_id ?? raw.id ?? '')
  const turnValue = String(raw.turn ?? 'white').toLowerCase()
  const ratings = (raw.ratings ?? {}) as Record<string, unknown>
  const rawStatus = String(raw.status ?? 'active').toLowerCase()
  const rawMode = String(raw.mode ?? 'human_vs_fly')
  const candidates = (raw.candidates as GameSnapshot['candidates']) ?? []
  return {
    ...(raw as unknown as GameSnapshot),
    id,
    game_id: id,
    mode: (rawMode === 'self_play' ? 'fly_self_play' : rawMode) as GameSnapshot['mode'],
    status: (rawStatus === 'completed' ? 'complete' : rawStatus) as GameSnapshot['status'],
    turn: turnValue === 'b' || turnValue === 'black' ? 'black' : 'white',
    move_history: (raw.move_history as GameSnapshot['move_history']) ?? [],
    candidates,
    selected_move: typeof raw.selected_move === 'string'
      ? raw.selected_move
      : candidates[0]?.uci ?? null,
    value: Number(raw.value ?? raw.evaluation ?? 0),
    evaluation: Number(raw.evaluation ?? raw.value ?? 0),
    confidence: Number(raw.confidence ?? 0),
    explanation: String(raw.explanation ?? raw.interpreted_decision_trace ?? ''),
    fly_animation: normalizeAnimation(raw.fly_animation),
    neural: normalizeNeural(raw.neural),
    fly_elo: (raw.fly_elo ?? raw.fly) as GameSnapshot['fly_elo'],
    opponent_elo: Number(raw.opponent_elo ?? ratings.opponent ?? 0) || undefined,
    timeline: Array.isArray(raw.timeline)
      ? (raw.timeline as Record<string, unknown>[]).map(normalizeTimeline)
      : [],
    started_at: typeof raw.started_at === 'string' ? raw.started_at : undefined,
    completed_at: typeof raw.completed_at === 'string' ? raw.completed_at : undefined,
  }
}

function normalizeSavedGame(raw: Record<string, unknown>): SavedGame {
  const rawMode = String(raw.mode ?? 'human_vs_fly')
  return {
    id: String(raw.id ?? raw.game_id ?? ''),
    mode: (rawMode === 'self_play' ? 'fly_self_play' : rawMode) as GameMode,
    result: typeof raw.result === 'string' ? raw.result : null,
    created_at: typeof raw.created_at === 'string'
      ? raw.created_at
      : typeof raw.started_at === 'string' ? raw.started_at : undefined,
    updated_at: typeof raw.updated_at === 'string'
      ? raw.updated_at
      : typeof raw.completed_at === 'string' ? raw.completed_at : undefined,
    move_count: Number(raw.move_count ?? raw.moves ?? 0),
    fly_elo_before: raw.fly_elo_before === undefined && raw.fly_rating_before === undefined
      ? undefined
      : Number(raw.fly_elo_before ?? raw.fly_rating_before),
    fly_elo_after: raw.fly_elo_after === undefined && raw.fly_rating_after === undefined
      ? undefined
      : Number(raw.fly_elo_after ?? raw.fly_rating_after),
  }
}

function normalizeEvent(raw: Record<string, unknown>): ServerEvent {
  const rawFrame = raw.frame && typeof raw.frame === 'object'
    ? raw.frame as Record<string, unknown>
    : undefined
  const streamedNeural = raw.type === 'neural_step' ? normalizeNeural(rawFrame) : undefined
  return {
    ...(raw as ServerEvent),
    game: raw.game && typeof raw.game === 'object'
      ? normalizeGame(raw.game as Record<string, unknown>)
      : undefined,
    snapshot: raw.snapshot && typeof raw.snapshot === 'object'
      ? normalizeGame(raw.snapshot as Record<string, unknown>)
      : undefined,
    frame: rawFrame && raw.type !== 'neural_step'
      ? normalizeTimeline(rawFrame)
      : undefined,
    neural: streamedNeural ?? normalizeNeural(raw.neural),
    fly_animation: normalizeAnimation(raw.fly_animation),
    error: typeof raw.error === 'string'
      ? raw.error
      : typeof raw.detail === 'string' ? raw.detail : undefined,
  }
}

function normalizeSystem(raw: Record<string, unknown>): SystemInfo {
  const connectome = (raw.connectome ?? {}) as Record<string, unknown>
  const agent = (raw.agent ?? {}) as Record<string, unknown>
  const recording = (raw.recording ?? {}) as Record<string, unknown>
  const runtime = (raw.runtime ?? {}) as Record<string, unknown>
  const checkpoint = runtime.checkpoint && typeof runtime.checkpoint === 'object'
    ? runtime.checkpoint as Record<string, unknown>
    : undefined
  return {
    name: 'Bug Brain Chess',
    version: String(raw.version ?? '0.1.0'),
    dataset: String(raw.dataset ?? connectome.dataset ?? 'male-cns:v1.0'),
    connectome_loaded: Number(connectome.node_count ?? raw.runtime_nodes ?? 0) > 0,
    biological_connectome: Boolean(raw.biological_connectome ?? connectome.biological),
    runtime_nodes: Number(raw.runtime_nodes ?? connectome.node_count ?? 0),
    runtime_edges: Number(raw.runtime_edges ?? connectome.edge_count ?? 0),
    device: String(raw.device ?? runtime.device ?? 'cpu'),
    stockfish_available: Boolean(raw.stockfish_available ?? runtime.stockfish_available),
    computer_backend: typeof runtime.computer_backend === 'string' ? runtime.computer_backend : undefined,
    checkpoint_loaded: Boolean(raw.checkpoint_loaded ?? runtime.checkpoint_loaded),
    checkpoint: typeof runtime.checkpoint === 'string'
      ? runtime.checkpoint
      : typeof checkpoint?.path === 'string' ? checkpoint.path : undefined,
    recording_enabled: Object.keys(recording).length > 0,
    notes: Array.isArray(raw.notes) ? raw.notes.map(String) : [
      String((agent.output as Record<string, unknown> | undefined)?.bootstrap ?? ''),
    ].filter(Boolean),
  }
}

function normalizeConnectome(raw: Record<string, unknown>): ConnectomeLayout {
  const nodes = ((raw.nodes ?? []) as Record<string, unknown>[]).map((node, displayIndex) => ({
    id: String(node.id ?? node.node_id ?? displayIndex),
    source_index: Number(node.index ?? displayIndex),
    position: (node.position ?? [0, 0, 0]) as [number, number, number],
    raw_position: node.raw_position as [number, number, number] | null | undefined,
    superclass: typeof node.superclass === 'string' ? node.superclass : undefined,
    region: typeof node.region === 'string' ? node.region : undefined,
    type: typeof node.type === 'string' ? node.type : undefined,
    side: typeof node.side === 'string' ? node.side : undefined,
  }))
  const edges = ((raw.edges ?? []) as Array<Record<string, unknown> | [number, number, number]>).map((edge) =>
    Array.isArray(edge)
      ? edge
      : [Number(edge.source), Number(edge.target), Number(edge.weight)] as [number, number, number],
  )
  const dataset = String(raw.dataset ?? 'male-cns:v1.0')
  return {
    dataset,
    version: dataset.split(':')[1] ?? 'v1.0',
    source: String(raw.source ?? 'HHMI Janelia MaleCNS v1.0 flat connectome'),
    biological: Boolean(raw.biological) && !Boolean(raw.synthetic),
    node_count: Number(raw.node_count ?? raw.total_nodes ?? nodes.length),
    edge_count: Number(raw.edge_count ?? raw.total_edges ?? edges.length),
    rendered_node_count: nodes.length,
    selection: Boolean(raw.sampled) ? 'weighted visualization sample' : 'complete runtime graph',
    nodes,
    edges,
    regions: Array.from(new Set(nodes.map((node) => node.region).filter(Boolean) as string[])),
  }
}

export const api = {
  health: () => request<{ status: string }>('/api/health'),
  system: async () => normalizeSystem(await request<Record<string, unknown>>('/api/system')),
  connectome: async () => normalizeConnectome(await request<Record<string, unknown>>('/api/connectome/visualization')),
  games: async () => {
    const value = await request<Record<string, unknown>[] | { games: Record<string, unknown>[] }>('/api/games')
    return (Array.isArray(value) ? value : value.games).map(normalizeSavedGame)
  },
  game: async (id: string) => {
    const encodedId = encodeURIComponent(id)
    const [game, timeline] = await Promise.all([
      request<Record<string, unknown>>(`/api/games/${encodedId}`),
      requestTimeline(id),
    ])
    return { ...normalizeGame(game), timeline }
  },
  currentGame: async (id: string) => normalizeGame(await request<Record<string, unknown>>(`/api/games/${encodeURIComponent(id)}`)),
  timeline: requestTimeline,
  resume: async (id: string) => normalizeGame(await request<Record<string, unknown>>(
    `/api/games/${encodeURIComponent(id)}/resume`, { method: 'POST' },
  )),
  timelineFrame: async (id: string, sequence: number) =>
    normalizeTimeline(await request<Record<string, unknown>>(`/api/games/${encodeURIComponent(id)}/timeline/${sequence}`)),
  createGame: async (
    mode: GameMode,
    humanColor: 'white' | 'black',
    difficulty: number,
    opponentRating?: number,
  ) =>
    normalizeGame(
      await request<Record<string, unknown>>('/api/games', {
        method: 'POST',
        headers: jsonHeaders,
        body: JSON.stringify({
          mode: mode === 'fly_self_play' ? 'self_play' : mode,
          human_color: humanColor,
          difficulty,
          ...(opponentRating === undefined ? {} : { opponent_rating: opponentRating }),
        }),
      }),
    ),
  move: async (id: string, move: string) =>
    normalizeGame(
      await request<Record<string, unknown>>(`/api/games/${encodeURIComponent(id)}/move`, {
        method: 'POST',
        headers: jsonHeaders,
        body: JSON.stringify({ move, uci: move }),
      }),
    ),
  resign: async (id: string) =>
    normalizeGame(
      await request<Record<string, unknown>>(`/api/games/${encodeURIComponent(id)}/resign`, {
        method: 'POST',
        headers: jsonHeaders,
      }),
    ),
  websocket(id: string, onEvent: (event: ServerEvent) => void, onState: (live: boolean) => void) {
    const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws'
    return openLiveConnection(`${scheme}://${window.location.host}/ws/games/${encodeURIComponent(id)}`, (message) => {
      try {
        const raw = JSON.parse(message.data) as Record<string, unknown>
        onEvent(normalizeEvent(raw))
      } catch {
        // Ignore malformed telemetry frames; gameplay remains available over REST.
      }
    }, onState)
  },
}
