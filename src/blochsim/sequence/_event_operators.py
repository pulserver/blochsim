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
    """SequenceModule factories, one per kind of event.

    Each field is called with the protocol's parameters for that event and
    decides which :class:`~blochsim.sequence.RfUse` and
    :class:`~blochsim.sequence.EventAction` its events carry. Assigning one
    selects, for example, a readout followed by an unbalanced gradient or a
    shaped excitation. The presets :data:`BALANCED_OPERATORS`, :data:`UNBALANCED_OPERATORS`,
    :data:`SPOILED_OPERATORS` and :data:`REFOCUSED_OPERATORS` cover the standard sequence
    families.

    Parameters
    ----------
    excitation : callable, default=Excitation
        Plays a pulse that tips magnetization into the transverse plane.
    refocusing : callable, default=Refocusing
        Plays a refocusing pulse, with the crusher gradients it sits between.
    inversion : callable, default=Inversion
        Plays an inversion and holds the timeline for the recovery after it.
    saturation : callable, default=Saturation
        Plays a saturation pulse.
    preparation : callable, default=Excitation
        Plays a pulse tagged as a preparation.
    other : callable, default=Excitation
        Plays a pulse tagged as other.
    readout : callable, default=AdcSample
        Plays an ADC sample and the rest of its repetition: whether the
        gradient after it is balanced, unbalanced (shifting every state by one
        order) or followed by spoiling.
    delay : callable, default=Delay
        Plays a wait.
    """

    #: What a pulse that tips magnetization into the transverse plane plays.
    excitation: Callable[..., SequenceModule] = Excitation
    #: What a refocusing pulse plays, including the gradients it sits between.
    refocusing: Callable[..., SequenceModule] = Refocusing
    #: What an inversion plays, and the recovery it holds the timeline for.
    inversion: Callable[..., SequenceModule] = Inversion
    #: What a saturation pulse plays.
    saturation: Callable[..., SequenceModule] = Saturation
    #: What a pulse tagged as a preparation plays.
    preparation: Callable[..., SequenceModule] = Excitation
    #: What a pulse tagged as other plays.
    other: Callable[..., SequenceModule] = Excitation
    #: What a sample and the rest of its repetition play -- which is where a
    #: sequence says whether it winds the states on, spoils them, or rewinds
    #: them.
    readout: Callable[..., SequenceModule] = AdcSample
    #: What a wait plays, which is nothing but time.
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
