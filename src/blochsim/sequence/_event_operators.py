"""SequenceModule sets a simulator plays its events with, and the presets for the standard sequence families."""

from __future__ import annotations

__all__ = [
    "BALANCED_OPERATORS",
    "REFOCUSED_OPERATORS",
    "SPOILED_OPERATORS",
    "UNBALANCED_OPERATORS",
    "EventOperators",
]

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ._operators import (
    AdcSample,
    Delay,
    Excitation,
    FISPSample,
    FSESample,
    Inversion,
    Refocusing,
    Saturation,
    SequenceModule,
    SPGRSample,
    bSSFPSample,
)


@dataclass(frozen=True)
class EventOperators:
    """Factories for sequence modules associated with each event type.

    Each factory receives the protocol parameters for an event and determines
    its :class:`~blochsim.sequence.RfUse` and
    :class:`~blochsim.sequence.EventAction`. A custom factory can specify,
    for example, a shaped excitation or an ADC followed by an EPG shift. The presets ``BALANCED_OPERATORS``, ``UNBALANCED_OPERATORS``,
    ``SPOILED_OPERATORS`` and ``REFOCUSED_OPERATORS`` cover the standard sequence
    families.

    Parameters
    ----------
    excitation : callable, default=Excitation
        Excitation pulse that tips magnetization into the transverse plane.
    refocusing : callable, default=Refocusing
        Refocusing pulse, including the crusher gradients.
    inversion : callable, default=Inversion
        Inversion pulse and subsequent recovery interval.
    saturation : callable, default=Saturation
        Saturation pulse.
    preparation : callable, default=Excitation
        RF preparation pulse.
    other : callable, default=Excitation
        RF pulse tagged as other.
    readout : callable, default=AdcSample
        ADC sample and subsequent gradient action: balanced, unbalanced
        (one configuration-order shift), or ideal transverse spoiling.
    delay : callable, default=Delay
        Free-evolution interval.

    Examples
    --------
    >>> from dataclasses import replace
    >>> from blochsim.sequence import REFOCUSED_OPERATORS, AdcSample
    >>> operators = replace(REFOCUSED_OPERATORS, readout=AdcSample)
    """

    #: Excitation pulse factory.
    excitation: Callable[..., SequenceModule] = Excitation
    #: Refocusing pulse factory, including crusher gradients.
    refocusing: Callable[..., SequenceModule] = Refocusing
    #: Inversion pulse and recovery factory.
    inversion: Callable[..., SequenceModule] = Inversion
    #: Saturation pulse factory.
    saturation: Callable[..., SequenceModule] = Saturation
    #: RF preparation pulse factory.
    preparation: Callable[..., SequenceModule] = Excitation
    #: Factory for other RF pulses.
    other: Callable[..., SequenceModule] = Excitation
    #: ADC and gradient-action factory.
    readout: Callable[..., SequenceModule] = AdcSample
    #: Free-evolution interval factory.
    delay: Callable[..., SequenceModule] = Delay


def _uncrushed(*args: Any, **kwargs: Any) -> SequenceModule:
    """Return a refocusing pulse with no crushers, as a balanced sequence plays."""
    return Refocusing(*args, crushed=False, **kwargs)


#: A readout the repetition rewinds after, and refocusing pulses left uncrushed.
BALANCED_OPERATORS = EventOperators(readout=bSSFPSample, refocusing=_uncrushed)
#: A readout followed by one unbalanced gradient.
UNBALANCED_OPERATORS = EventOperators(readout=FISPSample)
#: A readout followed by ideal transverse spoiling.
SPOILED_OPERATORS = EventOperators(readout=SPGRSample)
#: A refocusing pulse between its crushers, and the sample at the echo centre.
REFOCUSED_OPERATORS = EventOperators(readout=FSESample)
