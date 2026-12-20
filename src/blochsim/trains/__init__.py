"""Refocusing trains whose echoes follow a prescription.

Everything here runs on the host in double precision and takes and returns
NumPy arrays; importing it does not import PyTorch.
"""

from __future__ import annotations

__all__ = [
    "centre_echo_for_te",
    "variable_refocusing_flips",
    "effective_te",
    "prescribed_flips",
]

from ._busse import centre_echo_for_te, variable_refocusing_flips
from ._prescribed import effective_te, prescribed_flips
