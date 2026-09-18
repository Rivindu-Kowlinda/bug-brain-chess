from __future__ import annotations

import numpy as np
import torch

from brain import SparseRateDynamics
from connectome import ConnectomeGraph


def tiny_graph() -> ConnectomeGraph:
    return ConnectomeGraph(
        node_ids=np.asarray([10, 20, 30]),
        edge_index=np.asarray([[0, 1], [1, 2]]),
        edge_weight=np.asarray([9.0, 9.0]),
        coordinates=np.zeros((3, 3)),
        region_ids=np.zeros(3),
        region_names=np.asarray(["test"]),
    )


def test_sparse_direction_is_pre_to_post():
    dynamics = SparseRateDynamics(tiny_graph(), leak=1.0, gain=1.0, sign_policy="all_excitatory")
    state = torch.tensor([1.0, 0.0, 0.0])
    result = dynamics.step(state, torch.zeros(3))
    assert result[1] > 0
    assert result[2] == 0


def test_trace_emits_every_exact_state_and_delta():
    dynamics = SparseRateDynamics(tiny_graph(), leak=0.5, gain=0.8)
    drive = torch.tensor([0.4, 0.0, 0.0])
    trace = dynamics.run(drive, steps=4, start_step=12)
    assert trace.states.shape == (4, 3)
    assert trace.deltas.shape == (4, 3)
    assert len(trace.step_ms) == 4
    assert trace.propagation_ms >= 0
    torch.testing.assert_close(trace.states[0], trace.deltas[0])
    torch.testing.assert_close(trace.states[-1] - trace.states[-2], trace.deltas[-1])
    assert trace.start_step == 12
