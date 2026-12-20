"""Sequence descriptions and differentiable state-machine simulation."""

from __future__ import annotations

__all__ = [
    "SequenceDescription",
    "SequenceEvent",
    "ShimDefinition",
    "RfDefinition",
    "TissueProperties",
    "SimulationResult",
    "ReadoutModulation",
    "AdcRole",
    "EventAction",
    "EventType",
    "RfMode",
    "RfShape",
    "RfUse",
    "read_mrd_description",
    "rf_definition",
    "ideal_rf_definition",
    "compose_spinor",
    "ExactSliceProfile",
    "integrate_slice_profile",
    "EpgEngine",
    "pack_description",
    "simulate_subspace",
    "execution_device",
]

from ._accelerators import execution_device, pack_description
from ._description import (
    AdcRole,
    EventAction,
    EventType,
    RfDefinition,
    RfMode,
    RfShape,
    RfUse,
    SequenceDescription,
    SequenceEvent,
    ShimDefinition,
    ideal_rf_definition,
    rf_definition,
)
from ._mrd import read_mrd_description
from ._readout import ReadoutModulation
from ._simulation import (
    EpgEngine,
    SimulationResult,
    TissueProperties,
    simulate_subspace,
)
from ._transition import (
    ExactSliceProfile,
    compose_spinor,
    integrate_slice_profile,
)
