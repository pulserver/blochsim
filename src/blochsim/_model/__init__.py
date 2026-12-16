"""Signal-model authoring: the :class:`Simulator` base class and :func:`simulate`.

A subclass states its tissue properties, fixed values and event operators as
class attributes (``properties``, ``fixed``, ``definitions``, ``operators``
or one handler per slot); :class:`SpinPhysics` is the record they are
collected into.
"""

from __future__ import annotations

__all__ = [
    "BALANCED_OPERATORS",
    "REFOCUSED_OPERATORS",
    "SPOILED_OPERATORS",
    "UNBALANCED_OPERATORS",
    "EventOperators",
    "Simulator",
    "SpinPhysics",
    "simulate",
]

from ._run import simulate
from ._state_machine import (
    BALANCED_OPERATORS,
    REFOCUSED_OPERATORS,
    SPOILED_OPERATORS,
    UNBALANCED_OPERATORS,
    EventOperators,
    Simulator,
    SpinPhysics,
)
