"""Signal-model authoring: the :class:`SignalModel` base class and :func:`simulate`.

Models declare tissue properties and event operators directly on the class.
"""

from __future__ import annotations

__all__ = [
    "BALANCED_OPERATORS",
    "REFOCUSED_OPERATORS",
    "SPOILED_OPERATORS",
    "UNBALANCED_OPERATORS",
    "EventOperators",
    "SignalModel",
    "Simulator",
    "simulate",
]

from ._run import Simulator, simulate
from ._state_machine import (
    BALANCED_OPERATORS,
    REFOCUSED_OPERATORS,
    SPOILED_OPERATORS,
    UNBALANCED_OPERATORS,
    EventOperators,
    SignalModel,
)
