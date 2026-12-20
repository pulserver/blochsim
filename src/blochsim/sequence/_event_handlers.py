"""Map acquisition event roles to operator factories."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from . import _operators as op

__all__ = ["EventHandlers"]


@dataclass(frozen=True)
class EventHandlers:
    """Operator factories used to interpret RF and ADC roles in a signal model.

    A factory returns a :class:`~blochsim.sequence.SequenceModule`. Declare
    the operators required by the acquisition, including the assumed gradient
    actions. The same handlers can construct a synthetic layout and interpret
    a reduced description imported from Pulseq or MRD.

    Parameters
    ----------
    excitation : callable, default=excitation
        RF excitation.
    refocusing : callable, default=crushed_refocusing
        Refocusing RF pulse with explicit crusher shifts.
    inversion : callable, default=ideal_inversion
        Ideal longitudinal inversion.
    saturation : callable, default=off_resonance_pulse
        Off-resonance RF irradiation.
    preparation : callable, default=excitation
        RF preparation.
    other : callable, default=excitation
        Other RF pulse.
    readout : callable, default=sample
        ADC sample and any associated EPG action.
    wait : callable, default=wait
        Free-evolution interval in a synthetic layout.

    Examples
    --------
    >>> from blochsim.sequence import EventHandlers, excitation, crushed_refocusing, sample_echo_center
    >>> handlers = EventHandlers(excitation=excitation, refocusing=crushed_refocusing, readout=sample_echo_center)
    """

    excitation: Callable[..., op.SequenceModule] = op.excitation
    refocusing: Callable[..., op.SequenceModule] = op.crushed_refocusing
    inversion: Callable[..., op.SequenceModule] = op.ideal_inversion
    saturation: Callable[..., op.SequenceModule] = op.off_resonance_pulse
    preparation: Callable[..., op.SequenceModule] = op.excitation
    other: Callable[..., op.SequenceModule] = op.excitation
    readout: Callable[..., op.SequenceModule] = op.sample
    wait: Callable[..., op.SequenceModule] = op.wait
