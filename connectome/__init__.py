"""MaleCNS graph loading and runtime graph contracts."""

from .baselines import degree_preserving_rewire
from .graph import ConnectomeGraph, ConnectomeValidationError
from .loader import DEFAULT_CONNECTOME_CANDIDATES, load_connectome

__all__ = [
    "DEFAULT_CONNECTOME_CANDIDATES",
    "ConnectomeGraph",
    "ConnectomeValidationError",
    "degree_preserving_rewire",
    "load_connectome",
]
