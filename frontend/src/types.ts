export type GameMode =
  | 'human_vs_fly'
  | 'human_vs_computer'
  | 'fly_vs_engine'
  | 'fly_self_play'

export type ConnectionState = 'connecting' | 'live' | 'offline'

export type CandidateMove = {
  uci: string
  san: string
  probability: number
  score?: number
  centipawns?: number
  search_cp?: number
  policy_logit?: number
  tactical_events?: string[]
  explanation?: string
}

export type NeuralSummary = {
  mean?: number
  mean_absolute?: number
  peak?: number
  maximum?: number
  minimum?: number
  active_count?: number
  active_fraction?: number
  propagation_ms?: number
  energy?: number
  delta_l2?: number
}

export type NeuralSnapshot = {
  step: number
  step_in_move?: number
  total_steps?: number
  activity: number[]
  delta?: number[]
  neuron_ids?: Array<string | number>
  summary?: NeuralSummary
  biological?: boolean
  exact?: boolean
  source?: string
}

export type FlyAnimation = {
  state: 'idle' | 'thinking' | 'flying' | 'hovering' | 'selecting' | 'moving' | 'waiting' | 'win' | 'loss' | 'draw'
  source?: string | null
  target?: string | null
  progress?: number
  duration_ms?: number
  started_at?: string
  piece_type?: string
  replay?: boolean
}

export type TimelineFrame = {
  index?: number
  sequence?: number
  timestamp: string | number
  fen: string
  move?: string | null
  move_uci?: string | null
  san?: string | null
  ply?: number
  candidates?: CandidateMove[]
  selected_move?: string | null
  value?: number
  evaluation?: number
  confidence?: number
  explanation?: string
  neural?: NeuralSnapshot
  encoded_input?: number[]
  fly_animation?: FlyAnimation
  events?: string[]
  phase?: string
}

export type RatingSnapshot = {
  rating: number
  provisional: boolean
  games_played: number
  wins: number
  losses: number
  draws: number
  history?: Array<{ timestamp: string; rating: number; game_id?: string }>
}

export type GameSnapshot = {
  id: string
  game_id: string
  mode: GameMode
  fen: string
  status: 'waiting' | 'active' | 'thinking' | 'complete' | 'aborted' | 'error'
  turn: 'white' | 'black'
  human_color?: 'white' | 'black' | null
  fly_color?: 'white' | 'black' | 'both' | null
  termination_reason?: string | null
  sequence?: number
  opponent?: string
  rating_eligible?: boolean
  initial_fen?: string
  opponent_backend?: string
  opponent_rating_source?: string
  rated?: boolean
  rating_provenance?: {
    source: string
    opponent_rating?: number | null
    user_supplied: boolean
    backend: string
    eligible_for_fly_elo: boolean
    calibrated: boolean
    note: string
  }
  result?: string | null
  pgn?: string
  move_history: Array<string | { uci?: string; san?: string }>
  last_move?: string | null
  candidates: CandidateMove[]
  selected_move?: string | null
  value: number
  evaluation: number
  confidence: number
  explanation?: string
  tactical_events?: string[]
  neural?: NeuralSnapshot
  fly_animation?: FlyAnimation
  fly_elo?: RatingSnapshot | number
  opponent_elo?: number
  timeline?: TimelineFrame[]
  created_at?: string
  updated_at?: string
  started_at?: string
  completed_at?: string
  engine_label?: string | null
  training?: { status?: string; steps?: number; checkpoint?: string; note?: string; error?: string }
}

export type ConnectomeNode = {
  id: string | number
  source_index?: number
  position: [number, number, number]
  raw_position?: [number, number, number] | null
  superclass?: string
  region?: string
  type?: string
  side?: string
}

export type ConnectomeLayout = {
  dataset: string
  version: string
  source: string
  biological: boolean
  node_count: number
  edge_count: number
  rendered_node_count: number
  selection: string
  threshold?: number
  nodes: ConnectomeNode[]
  edges?: Array<[number, number, number]>
  regions?: string[]
  checksum?: string
}

export type SystemInfo = {
  name: string
  version: string
  dataset: string
  connectome_loaded: boolean
  biological_connectome: boolean
  runtime_nodes: number
  runtime_edges: number
  device: string
  stockfish_available: boolean
  computer_backend?: string
  checkpoint_loaded: boolean
  checkpoint?: string
  recording_enabled: boolean
  notes?: string[]
}

export type SavedGame = {
  id: string
  mode: GameMode
  result?: string | null
  created_at?: string
  updated_at?: string
  move_count?: number
  fly_elo_before?: number
  fly_elo_after?: number
}

export type ServerEvent = {
  type: string
  sequence?: number
  game?: GameSnapshot
  snapshot?: GameSnapshot
  frame?: TimelineFrame
  neural?: NeuralSnapshot
  fly_animation?: FlyAnimation
  message?: string
  error?: string
  detail?: string
}
