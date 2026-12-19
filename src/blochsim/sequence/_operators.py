"""Composable modules a sequence description is assembled from.

An operator is one module -- a pulse, a readout, a delay, a preparation --
that knows what it plays and how long it holds the timeline. :func:`compose`
lays modules end to end and turns their spans into the absolute timestamps a
description carries, which is the accumulator a builder would otherwise keep
for itself. A sequence whose timing is computed rather than accumulated calls
:meth:`SequenceModule.emit` at the time it wants instead.

An operator names a thing rather than an action -- ``AdcSample``, ``DephasingGradient``,
``FISPSample`` -- and is capitalized to say so, even where it is a function
rather than a class. ``bSSFPSample`` keeps the lowercase ``b`` the sequence is
written with everywhere else.

Operators speak only the vocabulary the fused kernels already implement: the
three event types, the four dephasing actions, and the RF and ADC roles. A
module that needs nothing beyond that -- a T2 preparation, a
magnetization-transfer preparation, a shaped or per-channel pulse -- is
written here and reaches the kernels with no change to them.

What an operator cannot say is *how much* a gradient dephases. A description
carries one crusher moment for the whole sequence and dephasing is quantized
to whole configuration orders, so a bipolar pair, a b-value of its own, or a
crusher of twice its neighbour's area have no representation here.
"""

from __future__ import annotations

__all__ = [
    "Delay",
    "DephasingGradient",
    "Excitation",
    "FSESample",
    "Inversion",
    "SequenceModule",
    "AdcSample",
    "Refocusing",
    "SPGRSample",
    "PSIFSample",
    "FISPSample",
    "SampledPulse",
    "Saturation",
    "Spoil",
    "bSSFPSample",
    "arrange_operators",
    "combine_operators",
    "operator",
    "operator_names",
    "register_operator",
]

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from ._description import (
    AdcRole,
    EventAction,
    EventType,
    RfUse,
    SequenceEvent,
)

# Seconds to the microseconds a description timestamps in.
_TO_US = 1e6


@dataclass(frozen=True)
class SequenceModule:
    """Composable sequence module with event generation and duration.

    The expression ``a @ b`` concatenates two modules in time to produce
    another sequence module.

    Parameters
    ----------
    emit : callable
        Maps the module start time (seconds) to its tuple of
        :class:`~blochsim.sequence.SequenceEvent` objects.
    duration_s : float or torch.Tensor, default=0.0
        Module duration in seconds. If zero, the next module starts at the same
        time.

    Examples
    --------
    >>> from blochsim.sequence import Delay, Excitation, arrange_operators
    >>> sequence = Excitation(0.5) @ Delay(1e-3)
    >>> events, duration_s = arrange_operators(sequence)
    >>> duration_s
    0.001
    """

    emit: Callable[[Any], tuple[SequenceEvent, ...]]
    duration_s: Any = 0.0

    def __matmul__(self, other: SequenceModule) -> SequenceModule:
        """Play ``self`` then ``other`` as one operator; durations add."""
        return combine_operators(
            self, other, duration_s=self.duration_s + other.duration_s
        )


def arrange_operators(
    *parts: SequenceModule | tuple[Any, SequenceModule], start_s: Any = 0.0
) -> tuple[tuple[SequenceEvent, ...], Any]:
    """Resolve the sequence modules into timestamped events.

    Modules without explicit offsets follow one another. A pair
    ``(offset_s, module)`` instead starts the module at an offset of
    ``offset_s`` seconds relative to ``start_s``. Return the event stream and
    its end time.

    Parameters
    ----------
    *parts : SequenceModule or tuple
        Operators in play order, or ``(offset_s, operator)`` pairs, in seconds.
    start_s : float or torch.Tensor, default=0.0
        Start time of the first operator, in seconds.

    Returns
    -------
    events : tuple of SequenceEvent
        Events at absolute times.
    end_s : float or torch.Tensor
        End time of the last operator, in seconds.

    Examples
    --------
    >>> from blochsim.sequence import Excitation, AdcSample, arrange_operators
    >>> events, duration_s = arrange_operators(Excitation(0.5), (2e-3, AdcSample()))
    >>> len(events), duration_s
    (2, 0.002)
    """
    events: list[SequenceEvent] = []
    cursor = start_s
    for part in parts:
        offset, played = part if isinstance(part, tuple) else (None, part)
        when = cursor if offset is None else start_s + offset
        events.extend(played.emit(when))
        cursor = when + played.duration_s
    return tuple(events), cursor


def combine_operators(
    *parts: SequenceModule | tuple[Any, SequenceModule], duration_s: Any
) -> SequenceModule:
    """Compose several sequence modules into a single module.

    Explicit time offsets in ``parts`` are measured from the start of the new
    module.

    Parameters
    ----------
    *parts : SequenceModule or tuple
        Operators in play order, or ``(offset_s, operator)`` pairs.
    duration_s : float or torch.Tensor
        Time the module holds the timeline, in seconds. Not derived from
        ``parts``, so an offset part may extend past it.

    Returns
    -------
    SequenceModule
        The parts as one operator that spans ``duration_s``.

    Examples
    --------
    >>> from blochsim.sequence import Excitation, AdcSample, arrange_operators, combine_operators
    >>> repetition = combine_operators(Excitation(0.5), (2e-3, AdcSample()), duration_s=5e-3)
    >>> arrange_operators(repetition, repetition)[1]
    0.01
    """

    def emit(start_s: Any) -> tuple[SequenceEvent, ...]:
        events, _ = arrange_operators(*parts, start_s=start_s)
        return events

    return SequenceModule(emit, duration_s)


def Excitation(
    flip_rad: Any,
    phase_rad: Any = 0.0,
    *,
    duration_s: Any = 0.0,
    definition_id: int = 0,
    frequency_hz: Any = 0.0,
    shim_id: int = 0,
    action: EventAction = EventAction.NONE,
) -> SequenceModule:
    """Construct an RF excitation event.

    The RF event is placed at the start of the module and tagged as an
    excitation. The rotation is defined by the referenced RF shape, rather
    than by the module duration. Definition 0 corresponds to the ideal hard
    pulse when using the default RF resources.

    Parameters
    ----------
    flip_rad : float or torch.Tensor
        Flip angle, in radians.
    phase_rad : float or torch.Tensor, default=0.0
        RF phase, in radians.
    duration_s : float or torch.Tensor, default=0.0
        Time held on the timeline, in seconds.
    definition_id : int, default=0
        RF definition ID; 0 denotes the ideal pulse.
    frequency_hz : float or torch.Tensor, default=0.0
        Frequency offset, in Hz.
    shim_id : int, default=0
        Transmit shim definition; 0 for none.
    action : EventAction, default=EventAction.NONE
        EPG gradient action associated with the pulse.

    Returns
    -------
    SequenceModule
        One RF event, tagged as an excitation, at the start of the module.

    Examples
    --------
    >>> from blochsim.sequence import Excitation, arrange_operators
    >>> events, duration_s = arrange_operators(Excitation(0.5, duration_s=1e-3))
    >>> len(events)
    1
    """

    def emit(start_s: Any) -> tuple[SequenceEvent, ...]:
        return (
            SequenceEvent.rf(
                _TO_US * start_s,
                definition_id,
                RfUse.EXCITATION,
                flip_rad,
                phase_rad,
                frequency_hz,
                shim_id,
                action=action,
            ),
        )

    return SequenceModule(emit, duration_s)


def Refocusing(
    flip_rad: Any,
    phase_rad: Any = 0.0,
    *,
    crushed: bool = True,
    duration_s: Any = 0.0,
    definition_id: int = 0,
    frequency_hz: Any = 0.0,
    shim_id: int = 0,
) -> SequenceModule:
    """Construct a refocusing RF event, with optional crusher gradients.

    The RF event is placed at the start of the module and tagged as a
    refocusing pulse. By default the EPG state is shifted by one order on
    each side of the pulse (``EventAction.CRUSH_BEFORE | CRUSH_AFTER``).

    Parameters
    ----------
    flip_rad : float or torch.Tensor
        Flip angle, in radians.
    phase_rad : float or torch.Tensor, default=0.0
        RF phase, in radians.
    duration_s : float or torch.Tensor, default=0.0
        Time held on the timeline, in seconds.
    definition_id : int, default=0
        RF definition ID; 0 denotes the ideal pulse.
    frequency_hz : float or torch.Tensor, default=0.0
        Frequency offset, in Hz.
    shim_id : int, default=0
        Transmit shim definition; 0 for none.
    crushed : bool, default=True
        Play an unbalanced gradient before and after the pulse.

    Returns
    -------
    SequenceModule
        One RF event, tagged as a refocusing pulse, at the start of the module.

    Examples
    --------
    >>> from blochsim.sequence import Refocusing, arrange_operators
    >>> events, duration_s = arrange_operators(Refocusing(3.1416))
    >>> len(events)
    1
    """
    action = (
        EventAction.CRUSH_BEFORE | EventAction.CRUSH_AFTER
        if crushed
        else EventAction.NONE
    )

    def emit(start_s: Any) -> tuple[SequenceEvent, ...]:
        return (
            SequenceEvent.rf(
                _TO_US * start_s,
                definition_id,
                RfUse.REFOCUSING,
                flip_rad,
                phase_rad,
                frequency_hz,
                shim_id,
                action=action,
            ),
        )

    return SequenceModule(emit, duration_s)


def Inversion(
    *,
    duration_s: Any = 0.0,
    flip_rad: Any = torch.pi,
    phase_rad: Any = 0.0,
    definition_id: int = 0,
) -> SequenceModule:
    """Construct an ideal inversion event.

    The EPG engine applies inversion efficiency to the longitudinal states,
    ``Mz -> -efficiency * Mz``, rather than performing an RF rotation.
    The ideal inversion does not deposit RF energy in a semisolid pool;
    use :func:`Saturation` to model saturation by an RF preparation.

    Parameters
    ----------
    duration_s : float or torch.Tensor, default=0.0
        Time held on the timeline, in seconds.
    flip_rad : float or torch.Tensor, default=torch.pi
        Nominal flip angle, in radians.
    phase_rad : float or torch.Tensor, default=0.0
        RF phase, in radians.
    definition_id : int, default=0
        RF definition ID; 0 denotes the ideal pulse.

    Returns
    -------
    SequenceModule
        One RF event, tagged as an inversion, at the start of the module.

    Examples
    --------
    >>> from blochsim.sequence import Inversion, arrange_operators
    >>> events, duration_s = arrange_operators(Inversion())
    >>> len(events)
    1
    """

    def emit(start_s: Any) -> tuple[SequenceEvent, ...]:
        return (
            SequenceEvent.rf(
                _TO_US * start_s,
                definition_id,
                RfUse.INVERSION,
                flip_rad,
                phase_rad,
            ),
        )

    return SequenceModule(emit, duration_s)


def Saturation(
    definition_id: int,
    flip_rad: Any,
    *,
    offset_hz: Any = 0.0,
    phase_rad: Any = 0.0,
    duration_s: Any = 0.0,
    shim_id: int = 0,
) -> SequenceModule:
    """Construct an off-resonance RF saturation event.

    The semisolid-pool saturation depends on the referenced RF waveform and the
    offset frequency relative to its absorption lineshape. The free-water
    magnetization is rotated about the effective field of the off-resonance
    waveform, including the Bloch–Siegert effect at offsets far outside its
    bandwidth.

    Parameters
    ----------
    definition_id : int
        RF definition ID.
    flip_rad : float or torch.Tensor
        Flip angle, in radians.
    offset_hz : float or torch.Tensor, default=0.0
        Frequency offset from the centre frequency, in Hz.
    phase_rad : float or torch.Tensor, default=0.0
        RF phase, in radians.
    duration_s : float or torch.Tensor, default=0.0
        Time held on the timeline, in seconds.
    shim_id : int, default=0
        Transmit shim definition; 0 for none.

    Returns
    -------
    SequenceModule
        One RF event at the start of the module, at frequency offset ``offset_hz``.

    Examples
    --------
    >>> from blochsim.sequence import Saturation, arrange_operators
    >>> events, duration_s = arrange_operators(Saturation(1, 0.5, offset_hz=1000.0))
    >>> len(events)
    1
    """

    def emit(start_s: Any) -> tuple[SequenceEvent, ...]:
        return (
            SequenceEvent.rf(
                _TO_US * start_s,
                definition_id,
                RfUse.EXCITATION,
                flip_rad,
                phase_rad,
                offset_hz,
                shim_id,
            ),
        )

    return SequenceModule(emit, duration_s)


def SampledPulse(
    waveform_rad_per_s: Any,
    dwell_s: float,
    *,
    phase_rad: Any = 0.0,
    offset_hz: Any = 0.0,
    definition_id: int = 0,
    shim_id: int = 0,
) -> SequenceModule:
    """Approximate a shaped pulse by instantaneous rotations between free-evolution intervals.

    A sample's integrated RF field determines the rotation at the centre of its
    dwell. Relaxation, precession and exchange evolve between instantaneous
    rotations (hard-pulse approximation [1]_). Complex samples specify both
    rotation angle and axis; real samples specify a signed rotation angle.
    An RF frequency offset introduces a phase increment of
    ``-2 pi offset_hz`` rad/s relative to the start of the pulse. Array-valued
    phase or frequency offsets allow a batch of pulse trains.

    Parameters
    ----------
    waveform_rad_per_s : array-like
        Nutation rate (gamma times B1), one sample per dwell, in rad/s.
    dwell_s : float
        Sample duration, in seconds.
    phase_rad : float or torch.Tensor, default=0.0
        Phase of the whole pulse, in radians.
    offset_hz : float or torch.Tensor, default=0.0
        Frequency offset from the centre frequency, in Hz.
    definition_id : int, default=0
        RF definition every sample names; sets the power deposited in a
        semisolid pool. Non-zero requires a single offset.
    shim_id : int, default=0
        Transmit shim definition; 0 for none.

    Returns
    -------
    SequenceModule
        Holds the timeline for ``len(waveform) * dwell_s``.

    Raises
    ------
    ValueError
        If the waveform is empty or not one-dimensional, ``dwell_s`` is not
        positive, or a non-zero ``definition_id`` is played at more than one
        offset.

    References
    ----------
    .. [1] Pauly, J., Le Roux, P., Nishimura, D., Macovski, A., "Parameter
       relations for the Shinnar-Le Roux selective excitation pulse design
       algorithm", IEEE Transactions on Medical Imaging 10.1 (1991),
       pp. 53-65. https://doi.org/10.1109/42.75611

    Examples
    --------
    >>> import torch
    >>> from blochsim.sequence import SampledPulse, arrange_operators
    >>> pulse = SampledPulse(torch.full((100,), 500.0), 1e-5)
    >>> events, duration_s = arrange_operators(pulse)
    >>> round(duration_s, 6)
    0.001
    """
    samples = torch.as_tensor(waveform_rad_per_s)
    if samples.dim() != 1 or samples.numel() == 0:
        raise ValueError("a sampled pulse is a non-empty one-dimensional waveform")
    if not float(dwell_s) > 0.0:
        raise ValueError(f"dwell_s must be positive, not {dwell_s!r}")
    offset = torch.as_tensor(offset_hz, dtype=torch.float64)
    if definition_id != 0 and offset.numel() != 1:
        raise ValueError(
            "a semisolid pool reads its lineshape at one offset, so a sampled "
            "pulse naming a definition is played at one offset for every train"
        )
    frequency_hz = float(offset.reshape(-1)[0]) if offset.numel() == 1 else 0.0
    if samples.is_complex():
        areas = samples.abs() * dwell_s
        turns = samples.angle()
    else:
        areas = samples * dwell_s
        turns = torch.zeros_like(samples, dtype=torch.float64)
    middle_s = (torch.arange(samples.numel(), dtype=torch.float64) + 0.5) * dwell_s
    phases = (
        torch.as_tensor(phase_rad)[..., None]
        + turns
        - 2.0 * torch.pi * offset[..., None] * middle_s
    )
    # A value per train leads the axis a train count is read from, and a
    # plain number stays one so a train of a thousand samples packs as fast
    # as a train of a thousand ideal pulses.
    flips = list(areas.unbind(0)) if areas.requires_grad else areas.tolist()
    if phases.requires_grad:
        per_sample = list(phases.movedim(-1, 0).unbind(0))
    elif phases.dim() == 1:
        per_sample = phases.tolist()
    else:
        per_sample = list(phases.movedim(-1, 0).unbind(0))
    offsets_s = middle_s.tolist()

    def emit(start_s: Any) -> tuple[SequenceEvent, ...]:
        return tuple(
            SequenceEvent.rf(
                _TO_US * (start_s + at_s),
                definition_id,
                RfUse.EXCITATION,
                flip,
                phase,
                frequency_hz,
                shim_id,
            )
            for at_s, flip, phase in zip(offsets_s, flips, per_sample, strict=True)
        )

    return SequenceModule(emit, samples.numel() * dwell_s)


def AdcSample(
    phase_rad: Any = 0.0,
    *,
    role: AdcRole = AdcRole.SINGLE,
    is_echo: bool = True,
    duration_s: Any = 0.0,
    action: EventAction = EventAction.NONE,
) -> SequenceModule:
    """Sample the transverse magnetization.

    Apply ADC phase demodulation to the transverse magnetization at the start
    of the module. The duration specifies the time until a subsequent module
    begins, rather than a finite ADC sampling interval.

    Parameters
    ----------
    phase_rad : float or torch.Tensor, default=0.0
        Demodulation phase, in radians.
    role : AdcRole, default=AdcRole.SINGLE
        Role of the sample in the event stream.
    is_echo : bool, default=True
        Whether the sample is at the k-space origin.
    duration_s : float or torch.Tensor, default=0.0
        Time held on the timeline, in seconds.
    action : EventAction, default=EventAction.NONE
        EPG gradient action after sampling, e.g. ``SPOIL_AFTER``.

    Returns
    -------
    SequenceModule
        One ADC event at the start of the module.

    Examples
    --------
    >>> from blochsim.sequence import AdcSample, arrange_operators
    >>> events, duration_s = arrange_operators(AdcSample())
    >>> len(events)
    1
    """

    def emit(start_s: Any) -> tuple[SequenceEvent, ...]:
        return (
            SequenceEvent.adc(
                _TO_US * start_s,
                role,
                phase_rad,
                is_echo=is_echo,
                action=action,
            ),
        )

    return SequenceModule(emit, duration_s)


def Delay(duration_s: Any, *, action: EventAction = EventAction.NONE) -> SequenceModule:
    """Free-evolution interval, optionally preceded by a dephasing action.

    Precession, relaxation and exchange act for the specified duration.

    Parameters
    ----------
    duration_s : float or torch.Tensor
        Time held on the timeline, in seconds.
    action : EventAction, default=EventAction.NONE
        EPG gradient action at the start of the delay.

    Returns
    -------
    SequenceModule
        One wait event at the start of the module, spanning ``duration_s``.

    Examples
    --------
    >>> from blochsim.sequence import Delay, arrange_operators
    >>> events, duration_s = arrange_operators(Delay(2e-3))
    >>> len(events)
    1
    """

    def emit(start_s: Any) -> tuple[SequenceEvent, ...]:
        if action is EventAction.NONE:
            return (SequenceEvent.wait(_TO_US * start_s),)
        return (SequenceEvent(EventType.WAIT, _TO_US * start_s, (), action),)

    return SequenceModule(emit, duration_s)


def DephasingGradient() -> SequenceModule:
    """Instantaneous EPG gradient-induced coherence shift.

    Shift the transverse configurations by one order. The gradient dephasing
    across a voxel is set by the sequence description's
    ``crusher_dephasing_rad``.

    Returns
    -------
    SequenceModule
        One event, no duration.

    Examples
    --------
    >>> from blochsim.sequence import DephasingGradient, arrange_operators
    >>> events, duration_s = arrange_operators(DephasingGradient())
    >>> len(events)
    1
    """
    return SequenceModule(
        lambda start_s: (
            SequenceEvent(
                EventType.WAIT, _TO_US * start_s, (), EventAction.CRUSH_AFTER
            ),
        )
    )


def Spoil() -> SequenceModule:
    """Instantaneous ideal transverse spoiling.

    Discard the transverse magnetization of every EPG order, retaining the
    longitudinal configurations.

    Returns
    -------
    SequenceModule
        One event, no duration.

    Examples
    --------
    >>> from blochsim.sequence import Spoil, arrange_operators
    >>> events, duration_s = arrange_operators(Spoil())
    >>> len(events)
    1
    """
    return SequenceModule(
        lambda start_s: (
            SequenceEvent(
                EventType.WAIT, _TO_US * start_s, (), EventAction.SPOIL_AFTER
            ),
        )
    )


def bSSFPSample(
    phase_rad: Any = 0.0,
    *,
    duration_s: Any = 0.0,
    role: AdcRole = AdcRole.SINGLE,
    is_echo: bool = True,
) -> SequenceModule:
    """Sample a balanced SSFP signal, followed by a free-evolution interval.

    No EPG order shift or spoiling is applied after the ADC; the gradient
    balance over the repetition is assumed.

    Parameters
    ----------
    phase_rad : float or torch.Tensor, default=0.0
        Demodulation phase, in radians.
    duration_s : float or torch.Tensor, default=0.0
        Repetition time remaining after the sample, in seconds.
    role : AdcRole, default=AdcRole.SINGLE
        Role of the sample in the event stream.
    is_echo : bool, default=True
        Whether the sample is at the k-space origin.

    Returns
    -------
    SequenceModule
        Sample, then a delay of ``duration_s``; the module spans ``duration_s``.

    Examples
    --------
    >>> from blochsim.sequence import bSSFPSample, arrange_operators
    >>> events, duration_s = arrange_operators(bSSFPSample())
    >>> len(events)
    2
    """
    return combine_operators(
        AdcSample(phase_rad, role=role, is_echo=is_echo),
        Delay(duration_s),
        duration_s=duration_s,
    )


def FISPSample(
    phase_rad: Any = 0.0,
    *,
    duration_s: Any = 0.0,
    role: AdcRole = AdcRole.SINGLE,
    is_echo: bool = True,
) -> SequenceModule:
    """Sample a FISP signal, followed by an unbalanced gradient and delay.

    ADC precedes the EPG order shift, so it samples the current transverse
    coherence before dephasing.

    Parameters
    ----------
    phase_rad : float or torch.Tensor, default=0.0
        Demodulation phase, in radians.
    duration_s : float or torch.Tensor, default=0.0
        Repetition time remaining after the sample, in seconds.
    role : AdcRole, default=AdcRole.SINGLE
        Role of the sample in the event stream.
    is_echo : bool, default=True
        Whether the sample is at the k-space origin.

    Returns
    -------
    SequenceModule
        Sample, one unbalanced gradient, then a delay of ``duration_s``; the module spans ``duration_s``.

    Examples
    --------
    >>> from blochsim.sequence import FISPSample, arrange_operators
    >>> events, duration_s = arrange_operators(FISPSample())
    >>> len(events)
    3
    """
    return combine_operators(
        AdcSample(phase_rad, role=role, is_echo=is_echo),
        DephasingGradient(),
        Delay(duration_s),
        duration_s=duration_s,
    )


def PSIFSample(
    phase_rad: Any = 0.0,
    *,
    duration_s: Any = 0.0,
    role: AdcRole = AdcRole.SINGLE,
    is_echo: bool = True,
) -> SequenceModule:
    """Sample a PSIF signal after an unbalanced gradient.

    The EPG order shift precedes the ADC, which samples the refocused
    coherence from previously excited pathways (the T2-weighted reversed
    FISP component).

    Parameters
    ----------
    phase_rad : float or torch.Tensor, default=0.0
        Demodulation phase, in radians.
    duration_s : float or torch.Tensor, default=0.0
        Repetition time remaining after the sample, in seconds.
    role : AdcRole, default=AdcRole.SINGLE
        Role of the sample in the event stream.
    is_echo : bool, default=True
        Whether the sample is at the k-space origin.

    Returns
    -------
    SequenceModule
        Unbalanced gradient, sample, then a delay of ``duration_s``; the module spans ``duration_s``.

    Examples
    --------
    >>> from blochsim.sequence import PSIFSample, arrange_operators
    >>> events, duration_s = arrange_operators(PSIFSample())
    >>> len(events)
    3
    """
    return combine_operators(
        DephasingGradient(),
        AdcSample(phase_rad, role=role, is_echo=is_echo),
        Delay(duration_s),
        duration_s=duration_s,
    )


def SPGRSample(
    phase_rad: Any = 0.0,
    *,
    duration_s: Any = 0.0,
    role: AdcRole = AdcRole.SINGLE,
    is_echo: bool = True,
) -> SequenceModule:
    """Spoiled gradient-echo readout: a sample, then ideal transverse spoiling.

    Parameters
    ----------
    phase_rad : float or torch.Tensor, default=0.0
        Demodulation phase, in radians.
    duration_s : float or torch.Tensor, default=0.0
        Repetition time remaining after the sample, in seconds.
    role : AdcRole, default=AdcRole.SINGLE
        Role of the sample in the event stream.
    is_echo : bool, default=True
        Whether the sample is at the k-space origin.

    Returns
    -------
    SequenceModule
        Sample, ideal spoiling, then a delay of ``duration_s``; the module spans ``duration_s``.

    Examples
    --------
    >>> from blochsim.sequence import SPGRSample, arrange_operators
    >>> events, duration_s = arrange_operators(SPGRSample())
    >>> len(events)
    3
    """
    return combine_operators(
        AdcSample(phase_rad, role=role, is_echo=is_echo),
        Spoil(),
        Delay(duration_s),
        duration_s=duration_s,
    )


def FSESample(
    phase_rad: Any = 0.0,
    *,
    duration_s: Any = 0.0,
    is_echo: bool = True,
) -> SequenceModule:
    """Sample a spin echo at its centre, followed by a delay.

    The readout itself applies no EPG order shift; the refocusing modules
    specify the crusher gradients.

    Parameters
    ----------
    phase_rad : float or torch.Tensor, default=0.0
        Demodulation phase, in radians.
    duration_s : float or torch.Tensor, default=0.0
        Echo spacing remaining after the sample, in seconds.
    is_echo : bool, default=True
        Whether the sample is at the k-space origin.

    Returns
    -------
    SequenceModule
        Sample, then a delay of ``duration_s``; the module spans ``duration_s``.

    Examples
    --------
    >>> from blochsim.sequence import FSESample, arrange_operators
    >>> events, duration_s = arrange_operators(FSESample())
    >>> len(events)
    2
    """
    return combine_operators(
        AdcSample(phase_rad, role=AdcRole.ECHO_CENTER, is_echo=is_echo),
        Delay(duration_s),
        duration_s=duration_s,
    )


_REGISTRY: dict[str, Callable[..., SequenceModule]] = {
    "excitation": Excitation,
    "refocusing": Refocusing,
    "inversion": Inversion,
    "saturation": Saturation,
    "sampled-pulse": SampledPulse,
    "readout": AdcSample,
    "delay": Delay,
    "dephase": DephasingGradient,
    "spoil": Spoil,
    "bssfp-readout": bSSFPSample,
    "ssfp-fid-readout": FISPSample,
    "ssfp-echo-readout": PSIFSample,
    "spgr-readout": SPGRSample,
    "fse-readout": FSESample,
}


def register_operator(name: str, factory: Callable[..., SequenceModule]) -> None:
    """Register an operator factory under a name.

    Parameters
    ----------
    name : str
        Case-insensitive name; underscores are normalized to hyphens.
    factory : callable
        Callable returning a :class:`SequenceModule` for its parameters.

    Raises
    ------
    ValueError
        If the name is already registered.

    Returns
    -------
    None

    Examples
    --------
    >>> from functools import partial
    >>> from blochsim.sequence import Excitation, operator, operator_names, register_operator
    >>> if "y-excitation" not in operator_names():
    ...     register_operator("y-excitation", partial(Excitation, phase_rad=1.57079632679))
    >>> operator("y_excitation")(0.5).duration_s
    0.0
    """
    normalized = name.lower().replace("_", "-")
    if normalized in _REGISTRY:
        raise ValueError(f"operator {name!r} is already registered")
    _REGISTRY[normalized] = factory


def operator(name: str) -> Callable[..., SequenceModule]:
    """Return the registered operator factory for a name.

    Parameters
    ----------
    name : str
        Case-insensitive; underscores are read as hyphens.

    Returns
    -------
    callable
        The factory, e.g. :func:`Excitation` for ``"excitation"``.

    Raises
    ------
    ValueError
        If no operator of that name is registered.

    Examples
    --------
    >>> from blochsim.sequence import operator
    >>> operator("excitation")(0.5).duration_s
    0.0
    """
    normalized = name.lower().replace("_", "-")
    try:
        return _REGISTRY[normalized]
    except KeyError as error:
        raise ValueError(f"unknown operator {name!r}") from error


def operator_names() -> tuple[str, ...]:
    """Return every registered operator name, in registration order.

    Returns
    -------
    tuple of str
        Lowercase hyphenated names, e.g. ``"ssfp-fid-readout"``.

    Examples
    --------
    >>> from blochsim.sequence import operator_names
    >>> "excitation" in operator_names()
    True
    """
    return tuple(_REGISTRY)
