"""Map acquisition event roles to operator classes."""

from __future__ import annotations

from dataclasses import dataclass, fields

from . import _operators as op

__all__ = ["EventHandlers"]


@dataclass(frozen=True)
class EventHandlers:
    """Operator classes used to interpret RF and ADC roles in a signal model.

    Each slot contains a subclass of :class:`~blochsim.operators.Operator`. Declare
    the operators required by the acquisition, including the assumed gradient
    actions. The same handlers can construct a synthetic layout and interpret
    a reduced description imported from Pulseq or MRD.

    Parameters
    ----------
    excitation : type[Operator], default=Excitation
        RF excitation.
    refocusing : type[Operator], default=Refocusing
        Refocusing RF pulse without crushers.
    inversion : type[Operator], default=IdealInversion
        Ideal longitudinal inversion.
    saturation : type[Operator], default=OffResonancePulse
        Off-resonance RF irradiation.
    preparation : type[Operator] or None, default=None
        RF preparation; None preserves its imported event.
    other : type[Operator] or None, default=None
        Other RF pulse; None preserves its imported event.
    unknown : type[Operator] or None, default=None
        Untagged RF pulse; None preserves its imported event.
    readout : type[Operator], default=Sample
        ADC sample and any associated EPG action.
    wait : type[Operator], default=Wait
        Free evolution in a synthetic layout or a Pulseq block without RF or ADC;
        receives ``duration_s`` for the whole block.

    Notes
    -----
    MRD streams without block durations cannot use custom wait handlers.

    Imported RF handlers accept keyword arguments ``flip_rad``, ``phase_rad``,
    and ``frequency_hz`` (``offset_hz`` for saturation), plus internal RF
    metadata. Custom handlers can accept that metadata as ``**kwargs`` and
    forward it to a native RF operator. Imported ADC handlers accept
    ``phase_rad``, ``role`` and ``is_echo``. A handler can explicitly
    consume metadata without using it,
    but arguments are not silently filtered by introspection.

    Examples
    --------
    >>> from blochsim import EventHandlers
    >>> from blochsim.operators import Excitation, CrushedRefocusing, SampleEchoCenter
    >>> handlers = EventHandlers(excitation=Excitation, refocusing=CrushedRefocusing, readout=SampleEchoCenter)
    """

    excitation: type[op.Operator] = op.Excitation
    refocusing: type[op.Operator] = op.Refocusing
    inversion: type[op.Operator] = op.IdealInversion
    saturation: type[op.Operator] = op.OffResonancePulse
    preparation: type[op.Operator] | None = None
    other: type[op.Operator] | None = None
    unknown: type[op.Operator] | None = None
    readout: type[op.Operator] = op.Sample
    wait: type[op.Operator] = op.Wait

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None and field.name in ("preparation", "other", "unknown"):
                continue
            if not isinstance(value, type) or not issubclass(value, op.Operator):
                raise TypeError(f"{field.name} must be an Operator class")
