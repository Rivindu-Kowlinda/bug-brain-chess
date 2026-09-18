# MaleCNS anatomical context

Source: [MaleCNS / FlyEM, HHMI Janelia and collaborators](https://male-cns.janelia.org/download/).
Data is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The application code's MIT license does not replace this data license.

The two shells come from the official Neuroglancer scene: `brain-shell-v2.2`
and `vnc-shell-v2`. We applied 4.8 µm vertex clustering to reduce mesh size,
then converted nanometres to native 8 nm voxel units. The soma context consists
of 28,000 brain and 6,000 cord locations sampled with a fixed seed from the
verified v1.0 annotation file, restricted to traced neurons with coordinates
and superclass annotations. No shapes or cell locations were invented.

These are display-only context assets, not additional simulated neurons. The
4,096-neuron runtime still supplies every activity pulse. The brain view shows
3,080 runtime cells; the full-CNS view shows all 4,096. The exact mapping to the
activity vector remains `source_index`.

See `provenance.json` for source URLs, transformations and SHA-256 checksums.
Rebuild with `.venv/bin/python scripts/prepare_brain_anatomy.py` from the project
root. Static geometry uses a rigid orientation and uniform scale in the viewer;
the runtime graph, weights, stored coordinates and neural values are untouched.
