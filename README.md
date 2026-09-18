# Bug Brain Chess

Bug Brain Chess is a runnable NeuroAI chess observatory built around the
versioned **MaleCNS v1.0** *Drosophila* connectome. A trainable chess encoder
injects the position into designated input populations, fixed sparse recurrent
dynamics propagate through retained biological edges, and an explicit
downstream/motor readout produces a legal move distribution and value estimate.
The exact neural tensor used by the policy is recorded, streamed, and rendered
in the 3D brain view.

The application is deliberately honest about what it is. The topology, retained
body IDs, soma coordinates, annotations, edge directions, and raw synapse counts
come from MaleCNS. Rate dynamics, neurotransmitter sign approximation,
normalization, chess interfaces, training loss, and move search are engineered.
The current untrained interface is assisted by a transparent in-process depth-2
alpha-beta bootstrap (42% connectome policy / 58% search score by default).
Stockfish does **not** choose Fly moves. The displayed 1200 rating is a clearly
marked provisional seed, not a measured strength claim.

## Run it

Prerequisites are Python 3.11+, Node.js 20+, and roughly 2.5 GB of free space
for the Python/Node environments plus the 1.109 GB source-data download.

```bash
bash scripts/setup.sh --with-data
npm run dev
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). The FastAPI service and
OpenAPI page are at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).
Development reloads watch application source folders only; dependency and test
trees are excluded so environment activity does not interrupt live games.

The data step downloads three official Feather artifacts with resumable HTTPS,
refuses checksum mismatches, and creates the deterministic runtime reduction.
To do those steps separately:

```bash
bash scripts/setup.sh
make data
make verify
```

Stockfish is optional for Human vs Computer, Fly vs Engine, offline labels, and
quality evaluation. When it is absent, opponent play falls back to the labelled
in-process search implementation and Stockfish-dependent scientific metrics are
reported as `null`, never estimated.

```bash
# macOS
brew install stockfish

# Debian/Ubuntu
sudo apt install stockfish

export STOCKFISH_PATH=/absolute/path/to/stockfish
```

Copy `.env.example` values into your environment when you need non-default
paths. Startup fails closed if the verified biological artifact is missing or
its source/artifact provenance does not match. A labelled development fallback
requires the explicit `BUGBRAIN_ALLOW_SYNTHETIC=1` opt-in.

## What is running

```text
23 named chess planes (1,472 values)
              │
              ▼
trainable input adapter → 434 sensory/ascending interface neurons
              │
              ▼
12 leaky-rate steps over a fixed 4,096-neuron / 208,165-edge sparse graph
              │
              ▼
640 descending/motor interface neurons → policy + value heads
              │
              ├── strict mask over the 20,480-action universal move space
              └── transparent alpha-beta bootstrap score (normal play only)
                              │
                              ▼
legal move → fly choreography → piece animation → next FEN
```

The 4,096-node reduction is induced from the complete 151,856,684-row official
segment-to-segment weights table. It retains exact MaleCNS `bodyId` values,
real directed synapse counts at weight >= 5, real soma coordinates, type,
superclass, instance, and consensus neurotransmitter metadata. Selection covers
a weighted structural core plus sensory, ascending, descending, and motor
populations. The full derivation, source schemas, exact hashes, licensing,
morphology paths, ROI catalogue, and population-count caveats are in
[docs/MALECNS_DATA.md](docs/MALECNS_DATA.md).

| Boundary | Biological source data | Engineered computation |
|---|---|---|
| Graph | retained IDs, pre→post topology, unsigned synapse counts | 4,096-node selection and weight>=5 threshold |
| Space | raw soma positions in 8 nm voxel units, annotations | display centring/scaling and point-cloud LOD |
| Dynamics | fixed retained connectivity | transmitter sign approximation, `log1p`, row normalization, leak, gain, `tanh` |
| Input | source sensory/ascending labels inform candidate population | 23-plane chess encoding and trainable projection |
| Output | source descending/motor labels inform candidate population | pooled policy/value heads and universal move decoder |
| Learning | topology is frozen | interface weights, replay objective, optimizer, checkpoints |

## Experience

- **Human vs Fly** runs the connectome-conditioned Fly path and updates its Elo
  when the game completes.
- **Human vs Computer** uses adjustable Stockfish strength when available and
  never invokes the connectome as the opponent.
- **Fly vs Engine** provides automated recorded calibration games when
  Stockfish is available. Bootstrap-fallback games are explicitly unrated and
  never update Fly Elo.
- **Fly Self-play** records both Fly sides without treating those games as
  independent Elo evidence.
- **Replay / Analysis** synchronizes FEN, move history, candidate distribution,
  interpreted trace, fly state, and lazily restored exact neural arrays.

The responsive React/TypeScript client includes a fully 3D board and procedural
pieces, captures, legal/previous/selected/check highlights, camera controls,
keyboard move fallback, a smooth articulated fly, a registered MaleCNS anatomical
brain view, change-triggered neuron pulses, region/threshold/selection controls, decision
metrics, persistent recordings, and a shared replay timeline. Explanation text
is labelled **engineered interpretation—not consciousness**.

The fruit fly is a locally modeled amber/red-eyed insect with dark veined wings,
body bristles, a segmented abdomen and six articulated legs. It hovers while
waiting, flies to its chosen piece, reaches with its forelegs and follows the
piece's shared 1.1-second move interval. Pieces finish at the exact tile surface;
both pieces animate during castling. The camera adapts to narrow screens.
The warm paper/olive interface keeps the board primary and the neural viewer
and decision evidence alongside it on desktop.

The fly waits **behind its own back rank**, facing the opponent. The camera stays
on the opposing side, including when observing a White fly against an engine;
tilt, limited horizontal rotation and zoom cannot reverse the two seats. During
its moves the fly reaches out, carries the piece and returns to its seat.

The neural viewer defaults to a stable frontal **brain-only** view, with a
Brain + nerve cord toggle, manual orbit, optional auto-rotation and an expanded
inspection view. Official MaleCNS brain/cord shells plus 34,000 sampled real soma
locations provide dim anatomical context; they are **not additional simulated
neurons**. The brain view includes 3,080 runtime neurons, versus all 4,096 in the
full-CNS view. Geometry is rigidly oriented and uniformly scaled, never reshaped.
The prepared binary assets total about 3 MB; source hashes and CC BY 4.0 credits
are in `frontend/public/anatomy/provenance.json` and `ATTRIBUTION.md`. Rebuild with
`.venv/bin/python scripts/prepare_brain_anatomy.py` (downloads ~94 MB of source
meshes on first use; reuses the verified local annotations).

Pulses encode **signed changes**, not persistent activation: warm white means
increasing and cool white means decreasing. They fully expire after 550 ms and
are disabled outside thinking steps. The initial absolute-change threshold is
0.001. Graph connections are optional/off by default, limited to 36 edges and
fade with the pulses; they are not anatomical axon reconstructions or measured
signal propagation. Replay deltas are recovered only between consecutive stored
thinking states; no first-step baseline is invented. Raw neuronal values and
policy inputs remain unchanged. Twelve exact neural frames
are presented over 1.8 seconds (`telemetry.neural_presentation_seconds`) so the
propagation can be seen; this is presentation pacing, not a claim of biological
spiking or slower computation. The brain panel identifies the current step.

Completed games show a prominent result and termination reason beside the board.
The reported 79-ply Fly/Engine position was a claimable threefold-repetition draw,
not an engine hang; that existing result is preserved. Disconnected live sessions
reconnect with backoff and a heartbeat; moves are never automatically resubmitted.

## Persistence and learning

SQLite runs in WAL mode under `recordings/`. Every game stores PGN, FEN and move
history, opponent/rating context, results, and timestamps. Timeline rows store
phase, candidates, legal-action probabilities, policy/value/search outputs,
events, fly animation, the encoded input, and the exact float32 neural state.
Numeric arrays use lossless NumPy serialization plus zlib compression.

At completion the service updates Elo immediately for rating-eligible games,
exposes history and performance by opponent band, samples only completed-game
decisions from the historical replay buffer, fine-tunes the trainable
policy/value interface, and writes a graph-identity-checked PyTorch checkpoint.
Uncalibrated bootstrap-opponent results are excluded even if a user supplies a
contextual rating. Training never mutates weights in the middle of a human
game. On restart, the newest compatible checkpoint recorded in the current
database is loaded automatically.

Inference, game creation and training share an exclusive model lock. Training
is deferred while **any saved Fly-using game remains active**, including after
a restart. The completion notice explains this queue. Use **Games → recording →
Return to game** to resume an old game, or resign it if you no longer want to
finish it. Viewing replay alone does not restart automated play. Failed training
rolls policy weights back. Self-play is recorded but excluded from fixed-colour
outcome labels.

To explicitly load a supervised model, set
`BUGBRAIN_CHECKPOINT_PATH=/absolute/path/to/checkpoint.pt` before startup.
Checkpoints use format v2 and validate node order, directed edges, weights,
signs, input/output masks, dynamics and recurrent/feed-forward mode. Legacy v1
smoke weights are not loaded; regenerate them using the training command below.
Only load trusted local PyTorch checkpoint files.

```bash
# Pipeline smoke, not a meaningful strength-training corpus.
.venv/bin/python scripts/train_supervised.py \
  --pgn tests/fixtures/supervised_smoke.pgn --max-positions 6 --epochs 1 \
  --checkpoint-dir checkpoints/smoke-v2

# Real training: supply a PGN corpus whose licence allows your intended use.
.venv/bin/python scripts/train_supervised.py --pgn /path/to/training.pgn \
  --stockfish-labels --stockfish-nodes 8000 --max-positions 2000 --epochs 2

# Controlled evaluation; increase the budgets for useful scientific evidence.
.venv/bin/python scripts/run_scientific_evaluation.py \
  --positions 20 --games 4 --max-plies 100 --recurrent-steps 12
```

## Verification

```bash
make verify       # source byte counts and SHA-256
make lint         # Python static checks
make test         # Python and frontend tests
make build        # production TypeScript/Vite build
```

The API exposes health/provenance, graph visualization geometry, Elo and
checkpoint histories, game creation/control, encoding inspection, paginated
timeline summaries, exact individual frames, and a per-game WebSocket. The
WebSocket emits all 12 exact connectome states for each Fly decision as well as
the complete `THINKING → FLYING → HOVERING → SELECTING → MOVING → WAITING`
choreography.

Verified on 2026-09-15: **48 Python tests and 20 frontend tests pass**, source
hash checks and lint pass, and the production build succeeds. Browser QA covered
play, exact replay, live reconnection and 390px/1440px responsive layouts. The
neural viewport reported roughly 57–60 FPS locally. An eight-decision CPU
benchmark measured median **15.7 ms propagation / 491 ms total decision**
(p95 872 ms total; about 246 MB peak process RSS). Intentional fly choreography
adds presentation time after the decision. Reproduce locally with:

```bash
.venv/bin/python scripts/benchmark_runtime.py --decisions 8 \
  --output recordings/experiments/runtime-benchmark.json
```

The production bundle is approximately 335 KB gzip, plus ~3 MB of separately
loaded anatomical assets; Vite reports a non-fatal
large-chunk advisory for the Three.js application. Python tests report two
upstream TestClient deprecation warnings.

## Research and current limits

The project includes degree-preserving rewired, generic recurrent,
feed-forward chess-policy, and search-only controls. Controlled evaluation uses
the same positions, seeds, recurrent/search budgets, interface shapes, games,
and ply limits, while optional Stockfish judging adds policy accuracy,
centipawn loss, blunder rate, and value error. Results are written as experiment
artifacts rather than baked into the UI.

No calibrated Elo or club-player-strength result is claimed yet. The included
bootstrap produces legal, non-randomly searched play immediately, but the
connectome interface still needs a substantial, licensed PGN/Stockfish-labelled
training run and held-out engine calibration before a strength claim would be
defensible. The browser renders soma points rather than all 9.3 GB of available
SWC morphology, and the runtime graph is a documented reduction rather than a
151.9-million-edge simulation. Those tradeoffs preserve inspectability and
interactive latency without disguising their scientific scope.

For exact recovery state, completed commands, measured smoke results, checkpoint
status, and the next experiment queue, see [PROJECT_STATE.md](PROJECT_STATE.md).

## Attribution and licences

MaleCNS v1.0 is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Please cite Berg et al., “Sexual dimorphism in the complete *Drosophila* male
central nervous system connectome,” *Cell* 189(18), 2026,
[doi:10.1016/j.cell.2026.08.015](https://doi.org/10.1016/j.cell.2026.08.015),
when using the biological data. The application code is MIT licensed; upstream
MaleCNS data remains under its own licence.
