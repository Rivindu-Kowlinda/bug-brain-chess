# MaleCNS v1.0 data and Bug Brain provenance

Status checked: **2026-09-15**. This document separates measurements and labels
provided by the MaleCNS release (**BIOLOGICAL**) from the choices made by this
application (**ENGINEERED**).

## Authoritative release, citation, and licence — BIOLOGICAL

- Official project: [Male CNS Connectome](https://male-cns.janelia.org/)
- Official data and access documentation: [Download the dataset](https://male-cns.janelia.org/download/)
- Official release notes: [v1.0, released 8 June 2026](https://male-cns.janelia.org/release/)
- neuPrint dataset: `male-cns:v1.0`
- neuPrint UUID: `4b2087c0fbe046bfaf0d60bc970e3e5d`
- neuPrint release metadata observed on 2026-09-15:
  `lastDatabaseEdit = "2026-03-28 11:56:30.222612573-04:00 / 2026-06-08T01:31:39-04:00 (segment property update)"`
- Producer collaboration: Janelia FlyEM, the University of Cambridge Drosophila
  Connectomics Group, MRC Laboratory of Molecular Biology, and Google Research
  Connectomics.
- Dataset licence: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
  (`CC BY 4.0`). Derivatives must preserve attribution and indicate changes.

The primary publication to cite is:

> Berg S, Beckett IR, Costa M, et al. Sexual dimorphism in the complete
> *Drosophila* male central nervous system connectome. *Cell*.
> 2026;189(18):5504-5526.e15.
> [doi:10.1016/j.cell.2026.08.015](https://doi.org/10.1016/j.cell.2026.08.015)

The authors' [paper-specific supplemental-data repository](https://github.com/flyconnectome/2025malecns)
is useful for derived analyses, but the versioned Janelia bucket and neuPrint
dataset above are the primary connectome sources.

## Why several correct-looking counts differ

Counts must always be reported with their inclusion rule. They are not
interchangeable.

| Scope | Count | Meaning |
|---|---:|---|
| Published paper census | 166,691 neurons | The manuscript's identified, proofread, annotated-neuron census. |
| v1.0 annotation rows with non-null `superclass` | 166,700 bodies | Current static v1.0 classified biological population. The nine-row difference from the paper is consistent with the v1.0 release's proofreading/annotation refinements; it must not be hidden by relabelling one count as the other. |
| All rows in the v1.0 body-annotation Feather file | 211,577 bodies | Includes traced neurons plus orphan, glial, unimportant, assignment, anchor, and other annotated segments. It is not a neuron census. |
| `status == "Traced"` in that file | 165,122 bodies | Reconstruction-status filter, independent of whether a soma coordinate or superclass exists. |
| Current neuPrint `:Neuron` nodes | 176,422 nodes | neuPrint's `Neuron` label also includes 9,722 nodes without a superclass. |
| Current neuPrint neuron-to-neuron `:ConnectsTo` relationships | 25,862,574 edges | Aggregated directed body-pair relationships; their standard `weight` values sum to 125,024,863 synaptic connections. |
| Full flat weight table | 151,856,684 rows | Directed **segment-to-segment** graph, including segments outside the curated neuron-only population. |
| This project's eligible pool | 139,652 neurons | `Traced` + non-null `somaLocation` + non-null `superclass`, de-duplicated by `bodyId`. |
| This project's runtime graph | 4,096 neurons / 208,165 edges | Documented induced reduction described below, not the whole MaleCNS. |

The current neuPrint metadata reports 45,656,140 presynaptic points and
311,833,243 postsynaptic points. The synapse-point export therefore has
357,489,383 rows; the partner export has one row for each postsynaptic partner
and therefore has 311,833,243 rows.

## Static files used by this project — BIOLOGICAL

All three inputs are official Apache Arrow Feather files under
`gs://flyem-male-cns/v1.0/connectome-data/flat-connectome/`. The SHA-256 values
below were recomputed from the complete local files. The MD5 values are the
official GCS object `md5Hash` values decoded to hexadecimal.

| File | Exact bytes | Rows | SHA-256 | GCS MD5 |
|---|---:|---:|---|---|
| [body annotations](https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/body-annotations-male-cns-v1.0-minconf-0.5.feather) | 14,483,314 | 211,577 | `2177e246113e4cfbf1e7772ec37c6da1955ff22e8063d0b1f833101f99a9a3b2` | `50a7718770c57220f160ba4f431ab89e` |
| [body neurotransmitters](https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/body-neurotransmitters-male-cns-v1.0.feather) | 43,282,834 | 1,835,518 | `95c9289220663abeb3409f3ad9e5a7f8a53f8093f5139d15502cd08da8879621` | `3d842b12fe5c49eefade528d7dd24a1f` |
| [full directed weights](https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/connectome-weights-male-cns-v1.0-minconf-0.5.feather) | 1,051,241,946 | 151,856,684 | `e35da783d1c686b2b58b3b87cd6a403ae43bfcfba8bff28e08ef752c1a56afc1` | `f30e9dcca25cfd021bf1e7b3d975599e` |

Together these inputs are 1,109,008,094 bytes (1.109 GB decimal; 1.033 GiB).
The locked machine-readable copy is
[`connectome/dataset_manifest.json`](../connectome/dataset_manifest.json).

### Exact Arrow schemas

The schemas below were read from the v1.0 Arrow file footers, not inferred from
examples.

**Body annotations (36 columns)**

- `bodyId: int64`
- `assignedOlHex1`, `assignedOlHex2`, `group`, `mancBodyid`, `mancGroup`,
  `mancSerial`, `mcnsSerial: float64` (nullable integer-like annotations are
  represented as floating point in this export)
- `statusLabel: dictionary<string, int8, ordered>`
- `somaLocation`, `tosomaLocation: list<int64>`
- `flywireType`, `instance`, `somaSide`, `superclass`, `type`, `vfbId`,
  `hemibrainType`, `itoleeHl`, `supertype`, `birthtime`, `mancType`, `subclass`,
  `synonyms`, `class`, `rootSide`, `somaNeuromere`, `trumanHl`, `dimorphism`,
  `matchingNotes`, `entryNerve`, `serialMotif`, `fruDsx`, `exitNerve`,
  `receptorType`, `status: string`

**Body neurotransmitters (10 columns)**

- `body: int64`
- `total_nt_predictions`, `celltype_total_nt_predictions: int32`
- `predicted_nt_confidence`, `celltype_predicted_nt_confidence: float64`
- `cell_type`, `predicted_nt`, `ground_truth`, `celltype_predicted_nt`,
  `consensus_nt: string`

This table covers synaptic bodies, not only the 166,700 classified neurons.
`consensus_nt` is a transmitter annotation; it is not itself a signed synaptic
efficacy because the postsynaptic receptor and other physiology matter.

**Full weights (3 columns)**

- `body_pre: int64` — presynaptic/source body ID
- `body_post: int64` — postsynaptic/target body ID
- `weight: int64` — non-negative count of qualifying synaptic connections

Thus an edge is directed `body_pre -> body_post`; the release does not supply a
chess-ready signed or normalized neural weight.

## Other official bulk artifacts — BIOLOGICAL

These files are documented on the [official download page](https://male-cns.janelia.org/download/).
Exact byte/row counts and GCS MD5 values below were checked against the current
objects and their Arrow footers on 2026-09-15.

| File | Exact bytes | Rows | GCS MD5 | Schema summary |
|---|---:|---:|---|---|
| [body stats](https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/body-stats-male-cns-v1.0-minconf-0.5.feather) | 778,062,826 | 88,384,522 | `404c3349c28580148e16815eb99f382a` | `body:int64`, `pre/post:int32`, `status_fine:dictionary`, `superclass/class/type/instance:string`, `downstream/synweight/rank:int64` |
| [synapse points](https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/syn-points-male-cns-v1.0-minconf-0.5.feather) | 13,061,489,098 | 357,489,383 | `c69d08758de07582035cc8843574493a` | `z/y/x:int32`, `kind:dictionary` (`PreSyn`/`PostSyn`), `conf:float32`, `sv/body:int64`, `point_id:uint64`, and the ROI fields below |
| [synaptic partners](https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/syn-partners-male-cns-v1.0-minconf-0.5.feather) | 6,777,179,098 | 311,833,243 | `58efcf712f8c4d4de5f2ad51e97def76` | `x/y/z_pre:int32`, `body_pre:int64`, `conf_pre:float32`, `x/y/z_post:int32`, `body_post:int64`, `conf_post:float32`, `primary_post:dictionary<string,int16>` |
| [per-t-bar transmitter predictions](https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/tbar-neurotransmitters-male-cns-v1.0.feather) | 2,651,680,218 | 45,656,140 | `51b02c11690662aedef28f86d394ff0d` | `point_id:uint64`, `x/y/z:int32`, `conf:float32`, `sv/body:int64`, `major/primary/split:dictionary`, and seven `nt_*_prob:float32` fields |

The seven t-bar probability fields are `nt_acetylcholine_prob`,
`nt_dopamine_prob`, `nt_gaba_prob`, `nt_glutamate_prob`,
`nt_histamine_prob`, `nt_octopamine_prob`, and `nt_serotonin_prob`.

The synapse-point ROI schema contains:

- `compartment`, `major`, `primary`, `superprimary`, `subprimary` dictionary
  labels with corresponding integer label columns;
- for each of `medulla`, `lobula`, and `lobula_plate`, on each of `r` and `l`,
  a `*_column` dictionary and `*_column_label:int16`;
- for those same structures and sides, a `*_layer` dictionary and
  `*_layer_label:int8`.

The seven documented flat files (the three project inputs plus body stats,
synapse points, partners, and t-bar predictions) total 24,377,419,334 bytes
(24.38 GB decimal; 22.70 GiB). Image/segmentation volumes are substantially
larger and should normally be streamed rather than mirrored.

The bucket also contains `significant-only` and `traced-only` weight variants,
but the official download page does not define them as the primary flat-graph
contract. This project deliberately downloads the documented full weights and
applies explicit, reproducible filters itself.

## Coordinates, morphology, and image volumes — BIOLOGICAL

- Native MaleCNS coordinates use isotropic `[8, 8, 8]` nm voxels. Feather
  `somaLocation` and synapse `x/y/z` values are voxel coordinates; multiply by
  8 for nanometres.
- `somaLocation` is one cell-body point, not a reconstruction of the neuron's
  full arbor.
- Native centreline SWCs are at
  `gs://flyem-male-cns/v1.0/segmentation/skeletons-malecns/skeletons-swc/`.
  Files are named `<bodyId>.swc`; their coordinates are in 8 nm units. The
  collection contains 211,573 SWCs and occupies 9,299,975,999 bytes.
- The same centreline skeletons in unsharded Neuroglancer precomputed format
  are at
  `gs://flyem-male-cns/v1.0/segmentation/skeletons-malecns/skeletons-precomputed/`.
  Coordinates are in 1 nm units. There are 211,573 body skeletons plus the
  36-byte `info` object, totalling 5,553,228,864 bytes.
- Mirrored SWC/precomputed collections are under
  `skeletons-malecns-mirrored/`. Skeletons transformed to JRC2018 unisex
  template space (1 micrometre units) are under `skeletons-unisex-template/`.
  The official page points to `navis-flybrains` for the transforms.
- The proofread segmentation is Neuroglancer precomputed `uint64` at 8 nm;
  the nucleus segmentation is `uint64` at 16 nm. The raw aligned EM is N5
  `uint8` at 8 nm, and a CLAHE/JPEG precomputed volume is supplied for
  interactive viewing.
- The authoritative interactive scene is the
  [v1.0 Neuroglancer scene](https://neuroglancer-demo.appspot.com/#!gs://flyem-male-cns/v1.0/male-cns-v1.0.json).

One skeleton can also be fetched without mirroring the collection:

```text
https://storage.googleapis.com/flyem-male-cns/v1.0/segmentation/skeletons-malecns/skeletons-swc/<bodyId>.swc
```

The neuPrint endpoint
`/api/skeletons/skeleton/male-cns:v1.0/<bodyId>?format=swc` provides the same
SWC representation through the API.

## Regions — BIOLOGICAL

The neuPrint `:Meta` node is the canonical machine-readable region catalogue:

- 5,619 ROI labels in `roiInfo`/`roiHierarchy`;
- 144 primary (also super-level) ROIs;
- 38 ROI entries marked as nerves;
- hierarchy root `CNS`, with children `CentralBrain`, `Optic(L)`, `Optic(R)`,
  `CV`, and `VNC`.

The large total includes nested antennal-lobe glomeruli, optic-lobe columns and
layers, neuropils, unspecified catch-all areas, and nerves. A neuron node's
`roiInfo` is JSON keyed by ROI, with counts such as `pre`, `post`, `upstream`,
`downstream`, and `synweight`. A `:ConnectsTo` edge has its own per-ROI
`roiInfo`. The standard neuPrint relationship properties in this release are
`weight`, `weightHP`, `weightHR`, and `roiInfo`; the metadata thresholds are
`postHighAccuracyThreshold=0.5`, `postHPThreshold=0.7`, and
`preHPThreshold=0.0`.

The static ROI image volumes include the brain neuropil segmentation at 256 nm
(`fullbrain-roi-v4`) and VNC neuropil segmentation at 256 nm
(`malecns-vnc-neuropil-roi-v0`).

## Descending and ascending populations — BIOLOGICAL

Use `superclass`, not a name-prefix heuristic, when selecting biological
populations. Exact v1.0 annotation counts are:

| `superclass` | Bodies |
|---|---:|
| `descending_neuron` | 1,314 |
| `descending_neuron_tbc` | 2 |
| `sensory_descending` | 12 |
| `efferent_descending` | 4 |
| `ascending_neuron` | 1,846 |
| `sensory_ascending` | 537 |
| `sensory_ascending_tbc` | 2 |
| `efferent_ascending` | 8 |

There are therefore 1,332 rows whose superclass contains `descending`, but the
canonical DN population is the 1,314 `descending_neuron` rows. The distinction
matters when defining a model output interface.

The authors also provide
[`dnan_cluster_function_20260509.csv`](https://github.com/flyconnectome/2025malecns/blob/main/supplemental_data/dnan_cluster_function_20260509.csv),
with columns `bodyId`, `type`, `type_lab`, `cluster`, `function`, and
`reference`. It contains the 1,314 canonical descending plus 1,846 canonical
ascending neurons (3,160 unique body IDs), assigned to 13 clusters. The current
CSV has 3,201 physical rows because some identical records are repeated, so a
consumer should de-duplicate by `bodyId` before joining it to v1.0 annotations.
Only 320 rows carry a non-empty literature-derived `function`; missing values
must remain unknown rather than being guessed.

## Access and acquisition

The public static HTTPS/GCS objects require no account. For supported
programmatic queries, the official page recommends creating a neuPrint account
and using its API token:

```python
from neuprint import Client, fetch_adjacencies, fetch_neurons

client = Client(
    "https://neuprint.janelia.org",
    dataset="male-cns:v1.0",
    token=token,
)
neurons, roi_counts = fetch_neurons("DNge104", client=client)
connections, neuron_info = fetch_adjacencies("DNge104", client=client)
```

Useful primary documentation:

- [neuprint-python query API](https://connectome-neuprint.github.io/neuprint-python/docs/queries.html)
- [neuPrint REST/OpenAPI description](https://neuprint.janelia.org/api/help/swagger.yaml)
- [neuPrint interactive explorer](https://neuprint.janelia.org/?dataset=male-cns%3Av1.0)

For this repository, the minimal reproducible acquisition/build is:

```bash
python scripts/acquire_malecns.py
python scripts/acquire_malecns.py --verify-only
python scripts/prepare_malecns.py --nodes 4096 --min-weight 5
```

`acquire_malecns.py` uses resumable HTTPS range requests and refuses a completed
file unless its exact byte count and SHA-256 match the locked manifest.

Acquisition tiers:

1. **Runtime graph (recommended):** the three locked Feather inputs, then build
   the 4,096-node NPZ. Download: 1.109 GB; runtime artifact: 990,352 bytes.
2. **Analysis plus selected morphology:** add SWCs only for retained or displayed
   `bodyId` values. This avoids downloading approximately 9.30 GB of all SWCs.
3. **Full flat connectome:** add body stats, synapse points, partner pairs, and
   per-t-bar predictions; total 24.38 GB before skeletons.
4. **Database mirror:** only for a real local neuPrint/Neo4j deployment. The
   official Neo4j 4.4.16 directory currently contains 251,752,665,322 bytes;
   its construction-input directory contains 193,978,239,316 bytes. These are
   not needed by Bug Brain Chess.
5. **EM and segmentation volumes:** stream subvolumes with TensorStore or
   CloudVolume. Do not attempt an unplanned complete mirror.

## The 4,096-node runtime reduction

### Retained from MaleCNS — BIOLOGICAL

The generated
[`malecns_v1_runtime.npz`](../connectome/data/processed/malecns_v1_runtime.npz)
retains:

- the exact 4,096 MaleCNS `bodyId` values (`node_ids`);
- 208,165 directed edges induced between those IDs, with all self-edges removed;
- each retained edge's unmodified non-negative synapse count in `edge_weight`
  (sum 6,683,234; minimum 5, maximum 2,591);
- raw `somaLocation` coordinates in MaleCNS 8 nm voxel units;
- source `type`, `instance`, `superclass`, and `consensus_nt` labels.

No biological node ID, retained direction, or raw edge count is trained or
rewired.

### Selection and neural model — ENGINEERED

[`scripts/prepare_malecns.py`](../scripts/prepare_malecns.py) performs this exact
deterministic reduction:

1. Keep annotation rows with `status == "Traced"`, a non-null `somaLocation`,
   and a non-null `superclass`; sort and de-duplicate by `bodyId`. This yields
   139,652 eligible neurons.
2. Scan the weight-sorted full edge table while `weight >= 5` (7,622,864 source
   rows). Score each eligible endpoint by summed `log1p(weight)` incident
   magnitude.
3. Force coverage from the highest-scoring eligible rows: up to 640 whose
   superclass contains `sensory`, up to 640 containing `descending` or `motor`,
   and up to 384 containing `ascending`. Overlap is de-duplicated.
4. Fill the remaining slots by weighted-degree score, select exactly 4,096,
   sort by `bodyId`, then retain only weight-at-least-five edges whose endpoints
   are both selected; discard self-edges.
5. Define the chess input candidate mask as superclass containing `sensory` or
   `ascending` (434 retained nodes). Define the output candidate mask as
   superclass containing `descending` or `motor` (640 retained nodes). These
   masks are application interfaces, not labels supplied by MaleCNS.
6. Define the runtime display-region label as `somaNeuromere` when present,
   otherwise `superclass`. This 28-label convenience field is not a replacement
   for neuPrint's 5,619-ROI hierarchy.

The retained superclass composition is 1,719 `cb_intrinsic`, 539
`descending_neuron`, 517 `vnc_intrinsic`, 462 `ol_intrinsic`, 402
`ascending_neuron`, 193 `visual_projection`, 131 `visual_centrifugal`, 93
`vnc_motor`, 28 `ol_sensory`, 8 `cb_motor`, 2 `efferent_ascending`, and 2
`vnc_sensory`.

Neurotransmitter-derived signs are explicitly engineered. The presynaptic
neuron's `consensus_nt` maps to `+1.0` for acetylcholine, `-1.0` for GABA or
glutamate, `+0.35` for dopamine/octopamine/serotonin/tyramine, and `+0.5` for
unknown, unclear, histamine, or any unhandled label. The stored derived value is

```text
edge_signed_weight = engineered_sign(presynaptic consensus_nt)
                     * log1p(raw_synapse_count)
```

This mapping is a modelling approximation, not a biological claim about
postsynaptic effect.

At runtime, [`brain/dynamics.py`](../brain/dynamics.py) normalizes the absolute
incoming derived magnitudes per postsynaptic neuron, constructs the fixed sparse
matrix in post-by-pre orientation, and applies a 12-step leaky rate recurrence:

```text
target  = tanh(gain * (W @ state + chess_input_current + bias))
state'  = state + leak * (target - state)
```

Defaults are `gain=0.88` and `leak=0.32`. The chess feature projection, input
current, recurrent dynamics, policy/value decoder, training objectives, and
move search are all **ENGINEERED**. The exact recurrent state used for move
selection is also the state sent to recordings and the live brain
visualization; there is no separate decorative firing generator.

For display only, raw soma coordinates are copied, median-centred, and divided
by the 95th-percentile radial distance. The stored NPZ coordinates remain in
their original 8 nm voxel space.

### Runtime artifact identity

- File: `connectome/data/processed/malecns_v1_runtime.npz`
- Exact size: 990,352 bytes
- SHA-256: `8349c1c01adcf68cfaf9787a9ec9b43215653614ae4a480e66103f935448ce13`
- Build metadata:
  [`malecns_v1_runtime.metadata.json`](../connectome/data/processed/malecns_v1_runtime.metadata.json)

Any change to source files, eligibility rules, quotas, weight threshold, sign
mapping, or serialization must produce a new runtime checksum and updated
metadata. A deterministic synthetic graph exists only as a loudly labelled
development fallback; it is never valid evidence that MaleCNS was loaded.
