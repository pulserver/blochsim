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
    refocusing : callable, default=refocusing
        Refocusing RF pulse without crushers.
    inversion : callable, default=ideal_inversion
        Ideal longitudinal inversion.
    saturation : callable, default=off_resonance_pulse
        Off-resonance RF irradiation.
    preparation : callable or None, default=None
        RF preparation; None preserves its imported event.
    other : callable or None, default=None
        Other RF pulse; None preserves its imported event.
    unknown : callable or None, default=None
        Untagged RF pulse; None preserves its imported event.
    readout : callable, default=sample
        ADC sample and any associated EPG action.
    wait : callable, default=wait
        Free-evolution interval in a synthetic layout.

    Notes
    -----
    Imported RF handlers accept keyword arguments ``flip_rad``, ``phase_rad``,
    ``definition_id``, ``shim_id`` and ``frequency_hz`` (``offset_hz`` for
    saturation). Imported ADC handlers accept ``phase_rad``, ``role`` and
    ``is_echo``. A handler can explicitly consume metadata without using it,
    but arguments are not silently filtered by introspection.

    Examples
    --------
    >>> from blochsim.sequence import EventHandlers, excitation, crushed_refocusing, sample_echo_center
    >>> handlers = EventHandlers(excitation=excitation, refocusing=crushed_refocusing, readout=sample_echo_center)
    """

    excitation: Callable[..., op.SequenceModule] = op.excitation
    refocusing: Callable[..., op.SequenceModule] = op.refocusing
    inversion: Callable[..., op.SequenceModule] = op.ideal_inversion
    saturation: Callable[..., op.SequenceModule] = op.off_resonance_pulse
    preparation: Callable[..., op.SequenceModule] | None = None
    other: Callable[..., op.SequenceModule] | None = None
    unknown: Callable[..., op.SequenceModule] | None = None
    readout: Callable[..., op.SequenceModule] = op.sample
    wait: Callable[..., op.SequenceModule] = op.wait
