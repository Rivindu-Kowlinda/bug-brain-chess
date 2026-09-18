# Bug Brain Chess — recovery state

Updated 2026-09-15. Worktree: `/Users/rivindu/Documents/tomfoolery/Bug Brain chess`.
This repository was built from an empty workspace; no initial commit has been made.

## Current status

The application runs with FastAPI on `127.0.0.1:8000` and Vite on
`127.0.0.1:5173` via `npm run dev`. The real MaleCNS artifact is present.
The user-requested second visual pass is complete: a larger amber/red-eyed fly
modeled after their reference, six jointed legs and reaching forelegs, veined
wing flapping and hovering, shared timed fly/piece paths, grounded chess pieces,
castling animation, board coordinates and a warm paper/olive responsive UI.
The scene is procedural 3D, not a photorealistic scan of the reference image.
The current dev-server command watches only application source folders, not
`.venv` or test/dependency trees; this fixes reload storms that interrupted live
WebSocket animation. The final live browser check reached the MOVING phase and
completed `e4 e5 Nf3 Nc6 Bc4 Bb4` with the connection intact.

## Follow-up: activity visibility, seating, and apparent stall

- The user's game `06b621fc-54f6-4373-b682-97e914f83d9c` completed after 79 plies
  with `threefold_repetition` (claimable next-move repetition). Its result and Elo
  were not changed. A result/reason banner now replaces ambiguous idle feedback;
  the reason survives restart via metadata or the existing completion frame.
- Exact reasoning frames are paced over 1.8 seconds with a step counter.
  The initial persistent-halo design was superseded by the anatomical pass below.
- Fly home is beyond its back rank; colour-aware camera sits opposite. Camera
  azimuth is constrained and panning disabled, so sides cannot get reversed.
  Fly/engine observes the White fly from Black's perspective. One fixed Black
  seat is used for the single avatar in self-play (both colours use one model).
- WebSocket heartbeat/backoff recovery, 45-second HTTP bounds, no move replay
  on uncertain responses, monotonic snapshot merging and locked resume checks.
- Browser verified the saved draw banner and a live neural step during castling
  in the earlier test game. Glow and source mapping render at about 60 FPS.

## Follow-up: anatomical brain and transient firing

- Real official MaleCNS brain and VNC surface meshes, decimated to 42,863 and
  30,426 vertices; 28,000 brain + 6,000 cord real soma positions as dim context.
  Assets total ~3 MB, carry CC BY 4.0 attribution and SHA-256 provenance under
  `frontend/public/anatomy/`. Rebuild with `scripts/prepare_brain_anatomy.py`.
- Stable frontal brain-only view (3,080 runtime neurons), whole-CNS toggle
  (all 4,096), region selection, manual orbit, optional rotation, expanded
  accessible inspection dialog and reset view. Rigid transform/shared scale
  only; simulation, topology and raw neuron coordinates are unchanged.
- Warm/cool pulses mean increasing/decreasing *model state*, not biological
  spikes. Change threshold defaults to 0.001; pulses extinguish within 550 ms
  and are disabled outside thinking steps. Context points never flash. Edges
  are off by default, limited to 36, and fade with the pulse envelope.
- Replay deltas derive from consecutive saved thinking states, including
  single-frame requests; no artificial first-step baseline is supplied.
- Browser verified real live decisions and replay pulses, quiet rest, brain
  and brain+cord views, expanded view and ~60 FPS. The existing QA game
  `fe61e6be-85c2-485e-bc0f-e899cc04154d` is now 12 plies; user matches untouched.

## Biological core and architecture

- Dataset: official `male-cns:v1.0`, release 2026-06-08, CC BY 4.0.
- Downloaded and SHA-256 verified: annotations (211,577 rows), transmitter
  annotations (1,835,518 rows), full directed weights (151,856,684 rows).
- Source total: 1,109,008,094 bytes; hashes in `connectome/dataset_manifest.json`.
- Runtime: 4,096 neurons, 208,165 directed edges, 434 inputs, 640 outputs,
  28 display regions; all retained soma coordinates are real.
- Selection: traced neurons with soma/superclass; weighted core plus sensory,
  ascending, descending and motor coverage; induced edges with >=5 synapses.
- Runtime NPZ SHA-256:
  `8349c1c01adcf68cfaf9787a9ec9b43215653614ae4a480e66103f935448ce13`.
- Encoder: 23 named planes / 1,472 values. Fixed sparse PyTorch rate dynamics,
  12 reasoning steps. Trainable input adapter and policy/value readout.
- Universal action space: 20,480; strict legal masking and python-chess rules.
- Normal Fly play blends 42% neural logit and 58% transparent depth-2 search.
  Stockfish is used for computer modes and offline labels/evaluation only.
- SQLite/WAL with lossless NumPy/zlib neural arrays, PGN, timelines, Elo and
  checkpoint history. WebSocket states and replay use the exact policy tensors.
- React/TypeScript/Three.js frontend, procedural fly and chess assets.
- Detailed source anatomy, schemas, licences and reduction: `docs/MALECNS_DATA.md`.

## Completed implementation

Graph acquisition, provenance checking, sparse propagation, input/output
interfaces, chess rules, Human vs Fly, Human vs Computer, Fly vs Engine,
self-play recording, legal keyboard controls, 3D views, neural streaming,
decision trace, replay, Elo, historical post-game training, checkpoints,
supervised PGN/Stockfish training, and five-arm scientific comparison are built.

Recent corrections include Black-side computer opening, exclusion of ambiguous
self-play labels, fail-closed NPZ provenance, opt-in synthetic data, unrated
fallback engines, and explicit checkpoint configuration. A shared model lock
and deferred post-game training are regression-tested, including across restart.
All saved active Fly games defer learning. Failed updates roll back the policy.
Checkpoint v2 binds weights to exact topology, interfaces, state mode and dynamics.
Restoration reads the newest timeline frames, including sequences beyond 5,000.
Saved games can reconnect/resume through the UI; replay alone starts no autoplay.
Invalid FENs are rejected; terminal starting positions finish correctly.

## Commands and evidence

```bash
bash scripts/setup.sh --with-data
npm run dev
make verify
make lint
make test
make build
.venv/bin/python scripts/benchmark_runtime.py --help
.venv/bin/python scripts/train_supervised.py --help
.venv/bin/python scripts/run_scientific_evaluation.py --help
```

- Latest Python test run: **48 passed**, two dependency deprecation warnings.
- Latest frontend: **20 tests passed**, production build and lint passed.
- All three downloaded source artifacts passed SHA-256 verification again.
- Browser QA: live move, foreleg grip in replay, live resume, 390px/1440px layout;
  roughly 57–60 FPS in the neural view, no new application console errors.
- Actual Human vs Fly smoke: `e2e4 e7e5`; 21 recorded frames; 4,096 exact neural
  values, 231 active neurons, 15.3 ms propagation, 253.3 ms total decision.
- Five-arm smoke: `recordings/experiments/scientific-smoke-20260915.json`;
  two positions, one 10-ply-limited game per arm, Stockfish 19 at 200 nodes.
  All legal; this tiny untrained experiment supports no playing-strength claim.
- Six-example supervised fixture smokes for MaleCNS and feed-forward each ran
  six optimizer steps and saved reports under `recordings/experiments/`.
- Their checkpoints are in `checkpoints/smoke/`. They are test artifacts and
  are **not** automatically loaded by the live application.
- New format-v2 12-step smokes: `recordings/experiments/supervised-v2-*-20260915.json`;
  six steps each, in-sample accuracy 0→1/3 (not held-out strength evidence).
  Weights in `checkpoints/smoke-v2/`; actual MaleCNS and feed-forward load checks
  passed. Old format-v1 smoke weights remain on disk but are now rejected.
- Benchmark: `recordings/experiments/runtime-benchmark-20260915.json`;
  8 CPU decisions, median propagation 15.66 ms, total 491.37 ms, p95 total
  872.25 ms, peak RSS 246,398,976 bytes. Presentation adds 1.8 seconds of paced
  neural frames plus fly choreography without changing the underlying tensors.
- Normal play currently uses seeded interfaces and a provisional 1200 Elo seed.
  No calibrated Elo or club-player strength is claimed.

## Remaining research work

1. Substantial licensed training data and held-out engine calibration are still
   required for a defensible strength claim. Online learning is implemented;
   improvement is not guaranteed without evaluation and model promotion gates.
2. Run powered, matched-budget ablations; the tiny smoke cannot demonstrate an
   advantage of biological topology or establish useful playing strength.
3. Optionally split the Three.js bundle and expand morphology beyond soma points.

## Known limits

The runtime is a documented reduction, not the full 151.9-million-edge graph.
The viewer uses real somata rather than complete SWC arbors. Transmitter sign,
normalization, dynamics, interfaces, search, and explanation text are engineered.
The current frontend bundle is about 335 KB gzip plus ~3 MB of anatomy assets. Keep the service bound to
localhost; internet deployment/authentication is outside the current setup.

Raw data, NPZ files, recordings, experiment reports, model weights and environments
are git-ignored local artifacts. Recreate them with the scripts above. Preserve
the SQLite database and checkpoints for ongoing learning between sessions.
