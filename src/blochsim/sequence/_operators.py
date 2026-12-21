"""Timed physical operations and their composition.

Native operators lower to the event vocabulary executed by the fused kernels.
A sequence operator groups operations in play order with optional time offsets.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import torch

from ..magnetization import EPGMagnetization
from ._description import AdcRole, EventAction, EventType, RfUse, SequenceEvent

_TO_US = 1e6


class _CustomOperator(NotImplementedError):
    """An operation requires the torch state path."""


class Operator:
    """Base class for a timed operation.

    The expression ``a @ b`` plays the two operators in order. Subclasses
    may specify how long they occupy the acquisition timeline, in seconds.

    Parameters
    ----------
    *parts : Operator or (float, Operator)
        Operations composed in order, or placed at offsets in seconds.
    duration_s : float, default=None
        Explicit duration of the composition; otherwise the duration of its last part.

    Attributes
    ----------
    duration_s : float
        Time occupied by this operation in seconds.

    Examples
    --------
    >>> from blochsim.operators import Operator
    >>> class NoOp(Operator):
    ...     def __call__(self, magnetization, tissue):
    ...         return magnetization
    >>> NoOp().duration_s
    0.0
    """

    duration_s: Any = 0.0
    _composition: Operator | None = None

    def __init__(self, *parts: Operator | tuple[Any, Operator], duration_s: Any = None):
        if parts or duration_s is not None:
            self._composition = _CompositeOperator(*parts, duration_s=duration_s)
            self.duration_s = self._composition.duration_s

    def __matmul__(self, other: Operator) -> Operator:
        """Play this operator followed by another."""
        if not isinstance(other, Operator):
            return NotImplemented
        return _CompositeOperator(self, other)

    def __call__(
        self, magnetization: EPGMagnetization, tissue: Mapping[str, torch.Tensor]
    ) -> EPGMagnetization:
        """Transform magnetization using public tissue parameters.

        Subclasses can implement arbitrary differentiable PyTorch operations.
        Return a new state of the same shape. If this operator has a nonzero
        duration, it is responsible for evolution during that duration.

        Parameters
        ----------
        magnetization : EPGMagnetization
            State at the start of the operation.
        tissue : mapping
            Public tissue parameter names mapped to PyTorch tensors.

        Returns
        -------
        EPGMagnetization
            Updated configuration states.
        """
        if self._composition is not None:
            return self._composition(magnetization, tissue)
        raise NotImplementedError("implement __call__() or compose native operators")

    def _emit(self, start_s: Any) -> tuple[SequenceEvent, ...]:
        """Lower to native events."""
        if self._composition is not None and type(self).__call__ is Operator.__call__:
            return self._composition._emit(start_s)
        raise _CustomOperator(f"{type(self).__name__} cannot lower to native events")


class _NativeOperator(Operator):
    """Internal representation of an operation supported by the fused engine."""

    def __init__(self, emit: Callable, duration_s: Any = 0.0):
        self._native_events = emit
        self.duration_s = duration_s

    def __call__(
        self, magnetization: EPGMagnetization, tissue: Mapping[str, torch.Tensor]
    ) -> EPGMagnetization:
        """Apply the operation eagerly to the state, including its duration.

        This path calls the native state-boundary kernels. ADCs do not collect
        signals when applying an operator directly. Supply T1 and T2 in ms
        and any additional supported public tissue parameters.

        Parameters
        ----------
        magnetization : EPGMagnetization
            State at the start of the operation.
        tissue : mapping
            Public tissue parameter names mapped to PyTorch tensors.

        Returns
        -------
        EPGMagnetization
            State after applying the operation, including its duration.
        """
        from ._custom import apply_to_state

        return apply_to_state(self, magnetization, tissue)

    def _emit(self, start_s: Any) -> tuple[SequenceEvent, ...]:
        if type(self).__call__ is not _NativeOperator.__call__:
            raise _CustomOperator(f"{type(self).__name__} overrides __call__()")
        return self._native_events(start_s)


class _CompositeOperator(Operator):
    """Play operators consecutively or at prescribed offsets.

    Parameters
    ----------
    *parts : Operator or tuple
        Operators in play order. A pair ``(offset_s, operator)`` starts
        that operator at an offset relative to the beginning of the sequence.
    duration_s : float or torch.Tensor, default=None
        Explicit time occupied by the sequence. By default, the time at
        the end of the last operator.

    Examples
    --------
    >>> from blochsim.operators import Excitation, Sample, Operator
    >>> repetition = Operator(Excitation(0.5), (2e-3, Sample()), duration_s=5e-3)
    >>> repetition.duration_s
    0.005
    """

    def __init__(self, *parts: Operator | tuple[Any, Operator], duration_s: Any = None):
        self.parts = tuple(parts)
        cursor = 0.0
        for part in self.parts:
            offset, operator = part if isinstance(part, tuple) else (None, part)
            if not isinstance(operator, Operator):
                raise TypeError("_CompositeOperator parts must be Operator instances")
            cursor = (cursor if offset is None else offset) + operator.duration_s
        self.duration_s = cursor if duration_s is None else duration_s

    def __call__(
        self, magnetization: EPGMagnetization, tissue: Mapping[str, torch.Tensor]
    ) -> EPGMagnetization:
        """Apply the operation eagerly to the state, including its duration.

        This path calls the native state-boundary kernels. ADCs do not collect
        signals when applying an operator directly. Supply T1 and T2 in ms
        and any additional supported public tissue parameters.

        Parameters
        ----------
        magnetization : EPGMagnetization
            State at the start of the operation.
        tissue : mapping
            Public tissue parameter names mapped to PyTorch tensors.

        Returns
        -------
        EPGMagnetization
            State after applying the operation, including its duration.
        """
        from ._custom import apply_to_state

        return apply_to_state(self, magnetization, tissue)

    def _emit(self, start_s: Any) -> tuple[SequenceEvent, ...]:
        if type(self).__call__ is not _CompositeOperator.__call__:
            raise _CustomOperator(f"{type(self).__name__} overrides __call__()")
        return _arrange_operators(*self.parts, start_s=start_s)[0]


def _arrange_operators(
    *parts: Operator | tuple[Any, Operator], start_s: Any = 0.0
) -> tuple[tuple[SequenceEvent, ...], Any]:
    """Resolve operators into timestamped native events and the end time."""
    events = []
    cursor = start_s
    for part in parts:
        offset, operator = part if isinstance(part, tuple) else (None, part)
        when = cursor if offset is None else start_s + offset
        events.extend(operator._emit(when))
        cursor = when + operator.duration_s
    return tuple(events), cursor


def _rf_resources(
    emit: Callable,
    waveform: Any,
    dwell_s: float | None,
    bandwidth_hz: float,
    shim: Any,
    band_frequency_offsets_hz: Any,
    band_bandwidth_hz: float | None,
    slice_samples: Any = None,
    spectral_absorption: bool = False,
) -> Callable:
    """Attach operator-local RF metadata without assigning transport IDs."""
    if waveform is None:
        if (
            dwell_s is not None
            or bandwidth_hz
            or band_frequency_offsets_hz is not None
            or band_bandwidth_hz is not None
        ):
            raise ValueError("RF envelope settings require waveform")
        spec = None
    else:
        if dwell_s is None:
            raise ValueError("waveform requires dwell_s")
        if isinstance(waveform, torch.Tensor) and waveform.requires_grad:
            raise ValueError("use SampledRFPulse for differentiable waveform samples")
        spec = (
            waveform,
            dwell_s,
            bandwidth_hz,
            None
            if band_frequency_offsets_hz is None
            else tuple(band_frequency_offsets_hz),
            band_bandwidth_hz,
        )
    if slice_samples is not None:
        from ._transition import across_the_slice

        slice_samples = across_the_slice(slice_samples)
    if (
        spec is None
        and shim is None
        and slice_samples is None
        and not spectral_absorption
    ):
        return emit

    def with_resources(start_s: Any) -> tuple[SequenceEvent, ...]:
        return tuple(
            replace(
                event,
                _waveform=spec,
                _shim=shim,
                _slice_samples=slice_samples,
                _spectral_absorption=bool(spectral_absorption),
            )
            for event in emit(start_s)
        )

    return with_resources


class Excitation(_NativeOperator):
    """Construct an RF excitation event.

    The RF event is placed at the start of the module and tagged as an
    excitation. A waveform defines the integrated rotation, independently of the
    module duration. The default is an ideal hard pulse.

    Parameters
    ----------
    flip_rad : float or torch.Tensor
        Flip angle, in radians.
    phase_rad : float or torch.Tensor, default=0.0
        RF phase, in radians.
    duration_s : float or torch.Tensor, default=0.0
        Time held on the timeline, in seconds.
    frequency_hz : float or torch.Tensor, default=0.0
        Frequency offset, in Hz.
    waveform : array-like, default=None
        Static complex envelope normalized to the specified flip angle.
        Prepare tensor envelopes outside differentiation transforms.
        None selects an instantaneous ideal rotation.
    dwell_s : float, default=None
        Sample duration in seconds; required with a waveform.
    bandwidth_hz : float, default=0.0
        Slice-select bandwidth in Hz. Zero denotes a nonselective pulse.
    shim : array-like, default=None
        Complex transmit weights, one per channel. Specify a shim for every
        RF operator in a static parallel-transmit layout.
    band_frequency_offsets_hz : sequence of float, default=None
        Centres of simultaneously excited bands, in Hz.
    band_bandwidth_hz : float, default=None
        Bandwidth of one band, in Hz.
    slice_samples : int, default=None
        Number of spatial positions for slice-profile integration. All RF
        operators share a consistent spatial grid; None leaves it unspecified.
    spectral_absorption : bool, default=False
        Integrate semisolid absorption over the RF power spectrum rather than
        evaluating it at the carrier frequency.

    Examples
    --------
    >>> from blochsim.operators import Excitation
    >>> Excitation(0.5).duration_s
    0.0
    """

    def __init__(
        self,
        flip_rad: Any,
        phase_rad: Any = 0.0,
        *,
        duration_s: Any = 0.0,
        _definition_id: int = 0,
        frequency_hz: Any = 0.0,
        _shim_id: int = 0,
        waveform: Any = None,
        dwell_s: float | None = None,
        bandwidth_hz: float = 0.0,
        shim: Any = None,
        band_frequency_offsets_hz: Any = None,
        band_bandwidth_hz: float | None = None,
        slice_samples: int | None = None,
        spectral_absorption: bool = False,
        _action: Any = EventAction.NONE,
    ):
        def emit(start_s: Any) -> tuple[SequenceEvent, ...]:
            return (
                SequenceEvent.rf(
                    _TO_US * start_s,
                    _definition_id,
                    RfUse.EXCITATION,
                    flip_rad,
                    phase_rad,
                    frequency_hz,
                    _shim_id,
                    action=_action,
                ),
            )

        super().__init__(
            _rf_resources(
                emit,
                waveform,
                dwell_s,
                bandwidth_hz,
                shim,
                band_frequency_offsets_hz,
                band_bandwidth_hz,
                slice_samples,
                spectral_absorption,
            ),
            duration_s,
        )


class _Refocusing(_NativeOperator):
    """Emit a refocusing event with the selected crusher action."""

    def __init__(
        self,
        flip_rad: Any,
        phase_rad: Any = 0.0,
        *,
        crushed: bool,
        dephasing_rad: float | None = None,
        duration_s: Any = 0.0,
        _definition_id: int = 0,
        frequency_hz: Any = 0.0,
        _shim_id: int = 0,
        waveform: Any = None,
        dwell_s: float | None = None,
        bandwidth_hz: float = 0.0,
        shim: Any = None,
        band_frequency_offsets_hz: Any = None,
        band_bandwidth_hz: float | None = None,
        slice_samples: int | None = None,
        spectral_absorption: bool = False,
    ):
        action = (
            EventAction.CRUSH_BEFORE | EventAction.CRUSH_AFTER
            if crushed
            else EventAction.NONE
        )

        def emit(start_s: Any) -> tuple[SequenceEvent, ...]:
            return (
                replace(
                    SequenceEvent.rf(
                        _TO_US * start_s,
                        _definition_id,
                        RfUse.REFOCUSING,
                        flip_rad,
                        phase_rad,
                        frequency_hz,
                        _shim_id,
                        action=action,
                    ),
                    _order_dephasing_rad=dephasing_rad,
                ),
            )

        super().__init__(
            _rf_resources(
                emit,
                waveform,
                dwell_s,
                bandwidth_hz,
                shim,
                band_frequency_offsets_hz,
                band_bandwidth_hz,
                slice_samples,
                spectral_absorption,
            ),
            duration_s,
        )


class Refocusing(_Refocusing):
    """Construct a refocusing RF event without crushers.

    The RF event is tagged as refocusing and applies no EPG order shift.

    Parameters
    ----------
    flip_rad : float or torch.Tensor
        Flip angle, in radians.
    phase_rad : float or torch.Tensor, default=0.0
        RF phase, in radians.
    duration_s : float or torch.Tensor, default=0.0
        Time held on the timeline, in seconds.
    frequency_hz : float or torch.Tensor, default=0.0
        Frequency offset, in Hz.
    waveform : array-like, default=None
        Static complex envelope normalized to the specified flip angle.
        Prepare tensor envelopes outside differentiation transforms.
        None selects an instantaneous ideal rotation.
    dwell_s : float, default=None
        Sample duration in seconds; required with a waveform.
    bandwidth_hz : float, default=0.0
        Slice-select bandwidth in Hz. Zero denotes a nonselective pulse.
    shim : array-like, default=None
        Complex transmit weights, one per channel. Specify a shim for every
        RF operator in a static parallel-transmit layout.
    band_frequency_offsets_hz : sequence of float, default=None
        Centres of simultaneously excited bands, in Hz.
    band_bandwidth_hz : float, default=None
        Bandwidth of one band, in Hz.
    slice_samples : int, default=None
        Number of spatial positions for slice-profile integration. All RF
        operators share a consistent spatial grid; None leaves it unspecified.
    spectral_absorption : bool, default=False
        Integrate semisolid absorption over the RF power spectrum rather than
        evaluating it at the carrier frequency.

    Examples
    --------
    >>> from blochsim.operators import Refocusing
    >>> Refocusing(3.14).duration_s
    0.0
    """

    def __init__(
        self,
        flip_rad: Any,
        phase_rad: Any = 0.0,
        *,
        duration_s: Any = 0.0,
        _definition_id: int = 0,
        frequency_hz: Any = 0.0,
        _shim_id: int = 0,
        waveform: Any = None,
        dwell_s: float | None = None,
        bandwidth_hz: float = 0.0,
        shim: Any = None,
        band_frequency_offsets_hz: Any = None,
        band_bandwidth_hz: float | None = None,
        slice_samples: int | None = None,
        spectral_absorption: bool = False,
    ):
        super().__init__(
            flip_rad,
            phase_rad,
            crushed=False,
            duration_s=duration_s,
            _definition_id=_definition_id,
            frequency_hz=frequency_hz,
            _shim_id=_shim_id,
            waveform=waveform,
            dwell_s=dwell_s,
            bandwidth_hz=bandwidth_hz,
            shim=shim,
            band_frequency_offsets_hz=band_frequency_offsets_hz,
            band_bandwidth_hz=band_bandwidth_hz,
            slice_samples=slice_samples,
            spectral_absorption=spectral_absorption,
        )


class CrushedRefocusing(_Refocusing):
    """Construct a refocusing RF event between two idealized crusher gradients.

    The RF event is placed at the start of the module and tagged as a
    refocusing pulse. The EPG state is shifted by one order on
    each side of the pulse.

    Parameters
    ----------
    flip_rad : float or torch.Tensor
        Flip angle, in radians.
    phase_rad : float or torch.Tensor, default=0.0
        RF phase, in radians.
    duration_s : float or torch.Tensor, default=0.0
        Time held on the timeline, in seconds.
    frequency_hz : float or torch.Tensor, default=0.0
        Frequency offset, in Hz.
    waveform : array-like, default=None
        Static complex envelope normalized to the specified flip angle.
        Prepare tensor envelopes outside differentiation transforms.
        None selects an instantaneous ideal rotation.
    dwell_s : float, default=None
        Sample duration in seconds; required with a waveform.
    bandwidth_hz : float, default=0.0
        Slice-select bandwidth in Hz. Zero denotes a nonselective pulse.
    shim : array-like, default=None
        Complex transmit weights, one per channel. Specify a shim for every
        RF operator in a static parallel-transmit layout.
    band_frequency_offsets_hz : sequence of float, default=None
        Centres of simultaneously excited bands, in Hz.
    band_bandwidth_hz : float, default=None
        Bandwidth of one band, in Hz.
    slice_samples : int, default=None
        Number of spatial positions for slice-profile integration. All RF
        operators share a consistent spatial grid; None leaves it unspecified.
    spectral_absorption : bool, default=False
        Integrate semisolid absorption over the RF power spectrum rather than
        evaluating it at the carrier frequency.

    dephasing_rad : float, default=None
        Phase dispersion in radians across a voxel for one EPG order.
        All dephasing operators must use the same calibration.

    Examples
    --------
    >>> from blochsim.operators import CrushedRefocusing
    >>> CrushedRefocusing(3.14).duration_s
    0.0
    """

    def __init__(
        self,
        flip_rad: Any,
        phase_rad: Any = 0.0,
        *,
        duration_s: Any = 0.0,
        dephasing_rad: float | None = None,
        _definition_id: int = 0,
        frequency_hz: Any = 0.0,
        _shim_id: int = 0,
        waveform: Any = None,
        dwell_s: float | None = None,
        bandwidth_hz: float = 0.0,
        shim: Any = None,
        band_frequency_offsets_hz: Any = None,
        band_bandwidth_hz: float | None = None,
        slice_samples: int | None = None,
        spectral_absorption: bool = False,
    ):
        super().__init__(
            flip_rad,
            phase_rad,
            crushed=True,
            dephasing_rad=dephasing_rad,
            duration_s=duration_s,
            _definition_id=_definition_id,
            frequency_hz=frequency_hz,
            _shim_id=_shim_id,
            waveform=waveform,
            dwell_s=dwell_s,
            bandwidth_hz=bandwidth_hz,
            shim=shim,
            band_frequency_offsets_hz=band_frequency_offsets_hz,
            band_bandwidth_hz=band_bandwidth_hz,
            slice_samples=slice_samples,
            spectral_absorption=spectral_absorption,
        )


class IdealInversion(_NativeOperator):
    """Construct an ideal inversion event.

    The EPG engine applies inversion efficiency to the longitudinal states,
    ``Mz -> -efficiency * Mz``, rather than performing an RF rotation.
    The ideal inversion does not deposit RF energy in a semisolid pool;
    use :class:`~blochsim.operators.OffResonancePulse` to model saturation by an RF preparation.

    Parameters
    ----------
    duration_s : float or torch.Tensor, default=0.0
        Time held on the timeline, in seconds.
    flip_rad : float or torch.Tensor, default=torch.pi
        Nominal flip angle, in radians.
    phase_rad : float or torch.Tensor, default=0.0
        RF phase, in radians.
    frequency_hz : float or torch.Tensor, default=0.0
        Carrier metadata; the ideal inversion is independent of frequency.

    Examples
    --------
    >>> from blochsim.operators import IdealInversion
    >>> IdealInversion().duration_s
    0.0
    """

    def __init__(
        self,
        *,
        duration_s: Any = 0.0,
        flip_rad: Any = torch.pi,
        phase_rad: Any = 0.0,
        _definition_id: int = 0,
        frequency_hz: Any = 0.0,
        _shim_id: int = 0,
    ):
        def emit(start_s: Any) -> tuple[SequenceEvent, ...]:
            return (
                SequenceEvent.rf(
                    _TO_US * start_s,
                    _definition_id,
                    RfUse.INVERSION,
                    flip_rad,
                    phase_rad,
                    frequency_hz,
                    _shim_id,
                ),
            )

        super().__init__(emit, duration_s)


class OffResonancePulse(_NativeOperator):
    """Construct an off-resonance RF saturation event.

    The semisolid-pool saturation depends on the RF waveform and the
    offset frequency relative to its absorption lineshape. The free-water
    magnetization is rotated about the effective field of the off-resonance
    waveform, including the Bloch–Siegert effect at offsets far outside its
    bandwidth.

    Parameters
    ----------
    flip_rad : float or torch.Tensor
        Flip angle, in radians.
    offset_hz : float or torch.Tensor, default=0.0
        Frequency offset from the centre frequency, in Hz.
    phase_rad : float or torch.Tensor, default=0.0
        RF phase, in radians.
    duration_s : float or torch.Tensor, default=0.0
        Time held on the timeline, in seconds.
    waveform : array-like, default=None
        Static complex envelope normalized to the specified flip angle.
        Prepare tensor envelopes outside differentiation transforms.
        None selects an instantaneous ideal rotation.
    dwell_s : float, default=None
        Sample duration in seconds; required with a waveform.
    bandwidth_hz : float, default=0.0
        Slice-select bandwidth in Hz. Zero denotes a nonselective pulse.
    shim : array-like, default=None
        Complex transmit weights, one per channel. Specify a shim for every
        RF operator in a static parallel-transmit layout.
    band_frequency_offsets_hz : sequence of float, default=None
        Centres of simultaneously excited bands, in Hz.
    band_bandwidth_hz : float, default=None
        Bandwidth of one band, in Hz.
    slice_samples : int, default=None
        Number of spatial positions for slice-profile integration. All RF
        operators share a consistent spatial grid; None leaves it unspecified.
    spectral_absorption : bool, default=False
        Integrate semisolid absorption over the RF power spectrum rather than
        evaluating it at the carrier frequency.

    Examples
    --------
    >>> from blochsim.operators import OffResonancePulse
    >>> OffResonancePulse(0.5, offset_hz=1000.0).duration_s
    0.0
    """

    def __init__(
        self,
        flip_rad: Any,
        *,
        offset_hz: Any = 0.0,
        phase_rad: Any = 0.0,
        duration_s: Any = 0.0,
        _definition_id: int = 0,
        _shim_id: int = 0,
        waveform: Any = None,
        dwell_s: float | None = None,
        bandwidth_hz: float = 0.0,
        shim: Any = None,
        band_frequency_offsets_hz: Any = None,
        band_bandwidth_hz: float | None = None,
        slice_samples: int | None = None,
        spectral_absorption: bool = False,
    ):
        def emit(start_s: Any) -> tuple[SequenceEvent, ...]:
            return (
                SequenceEvent.rf(
                    _TO_US * start_s,
                    _definition_id,
                    RfUse.EXCITATION,
                    flip_rad,
                    phase_rad,
                    offset_hz,
                    _shim_id,
                ),
            )

        super().__init__(
            _rf_resources(
                emit,
                waveform,
                dwell_s,
                bandwidth_hz,
                shim,
                band_frequency_offsets_hz,
                band_bandwidth_hz,
                slice_samples,
                spectral_absorption,
            ),
            duration_s,
        )


class SampledRFPulse(_NativeOperator):
    """Approximate a shaped pulse by instantaneous rotations between free-evolution intervals.

    A sample's integrated RF field determines the rotation at the centre of its
    dwell. Relaxation, precession and exchange evolve between instantaneous
    rotations (hard-pulse approximation). Complex samples specify both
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
    shim : array-like, default=None
        Complex static transmit weights, one per channel.

    Examples
    --------
    >>> from blochsim.operators import SampledRFPulse
    >>> SampledRFPulse([100.0, 100.0], 1e-3).duration_s
    0.002
    """

    def __init__(
        self,
        waveform_rad_per_s: Any,
        dwell_s: float,
        *,
        phase_rad: Any = 0.0,
        offset_hz: Any = 0.0,
        _definition_id: int = 0,
        _shim_id: int = 0,
        shim: Any = None,
    ):
        samples = torch.as_tensor(waveform_rad_per_s)
        if samples.dim() != 1 or samples.numel() == 0:
            raise ValueError("a sampled pulse is a non-empty one-dimensional waveform")
        if not float(dwell_s) > 0.0:
            raise ValueError(f"dwell_s must be positive, not {dwell_s!r}")
        offset = torch.as_tensor(offset_hz, dtype=torch.float64)
        if _definition_id != 0 and offset.numel() != 1:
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
                    _definition_id,
                    RfUse.EXCITATION,
                    flip,
                    phase,
                    frequency_hz,
                    _shim_id,
                )
                for at_s, flip, phase in zip(offsets_s, flips, per_sample, strict=True)
            )

        super().__init__(
            _rf_resources(emit, None, None, 0.0, shim, None, None),
            samples.numel() * dwell_s,
        )


class Sample(_NativeOperator):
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

    Examples
    --------
    >>> from blochsim.operators import Sample
    >>> Sample().duration_s
    0.0
    """

    def __init__(
        self,
        phase_rad: Any = 0.0,
        *,
        role: AdcRole = AdcRole.SINGLE,
        is_echo: bool = True,
        duration_s: Any = 0.0,
        _action: Any = EventAction.NONE,
    ):
        def emit(start_s: Any) -> tuple[SequenceEvent, ...]:
            return (
                SequenceEvent.adc(
                    _TO_US * start_s,
                    role,
                    phase_rad,
                    is_echo=is_echo,
                    action=_action,
                ),
            )

        super().__init__(emit, duration_s)


class Wait(_NativeOperator):
    """Free-evolution interval.

    Precession, relaxation and exchange act for the specified duration.

    Parameters
    ----------
    duration_s : float or torch.Tensor
        Time held on the timeline, in seconds.

    Examples
    --------
    >>> from blochsim.operators import Wait
    >>> Wait(0.005).duration_s
    0.005
    """

    def __init__(self, duration_s: Any, *, _action: Any = EventAction.NONE):
        def emit(start_s: Any) -> tuple[SequenceEvent, ...]:
            if _action is EventAction.NONE:
                return (SequenceEvent.wait(_TO_US * start_s),)
            return (SequenceEvent(EventType.WAIT, _TO_US * start_s, (), _action),)

        super().__init__(emit, duration_s)


class ShiftOrder(_NativeOperator):
    """Instantaneous EPG gradient-induced coherence shift.

    Shift the transverse configurations by one order. The gradient dephasing
    across a voxel calibrates the shared EPG order basis.

    Parameters
    ----------
    dephasing_rad : float, default=None
        Phase dispersion in radians across a voxel for one EPG order.

    Examples
    --------
    >>> from blochsim.operators import ShiftOrder
    >>> ShiftOrder().duration_s
    0.0
    """

    def __init__(self, *, dephasing_rad: float | None = None):
        super().__init__(
            lambda start_s: (
                SequenceEvent(
                    EventType.WAIT,
                    _TO_US * start_s,
                    (),
                    EventAction.CRUSH_AFTER,
                    _order_dephasing_rad=dephasing_rad,
                ),
            )
        )


class SpoilTransverse(_NativeOperator):
    """Instantaneous ideal transverse spoiling.

    Discard the transverse magnetization of every EPG order, retaining the
    longitudinal configurations.

    Examples
    --------
    >>> from blochsim.operators import SpoilTransverse
    >>> SpoilTransverse().duration_s
    0.0
    """

    def __init__(self):
        super().__init__(
            lambda start_s: (
                SequenceEvent(
                    EventType.WAIT, _TO_US * start_s, (), EventAction.SPOIL_AFTER
                ),
            )
        )


class SampleThenWait(_CompositeOperator):
    """Sample the transverse magnetization, then allow free evolution.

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

    Examples
    --------
    >>> from blochsim.operators import SampleThenWait
    >>> SampleThenWait(duration_s=0.005).duration_s
    0.005
    """

    def __init__(
        self,
        phase_rad: Any = 0.0,
        *,
        duration_s: Any = 0.0,
        role: AdcRole = AdcRole.SINGLE,
        is_echo: bool = True,
    ):
        super().__init__(
            Sample(phase_rad, role=role, is_echo=is_echo),
            Wait(duration_s),
            duration_s=duration_s,
        )


class SampleThenShift(_CompositeOperator):
    """Sample, shift the EPG configuration orders, then wait.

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

    dephasing_rad : float, default=None
        Phase dispersion in radians across a voxel for one EPG order.

    Examples
    --------
    >>> from blochsim.operators import SampleThenShift
    >>> SampleThenShift(duration_s=0.005).duration_s
    0.005
    """

    def __init__(
        self,
        phase_rad: Any = 0.0,
        *,
        duration_s: Any = 0.0,
        role: AdcRole = AdcRole.SINGLE,
        is_echo: bool = True,
        dephasing_rad: float | None = None,
    ):
        super().__init__(
            Sample(phase_rad, role=role, is_echo=is_echo),
            ShiftOrder(dephasing_rad=dephasing_rad),
            Wait(duration_s),
            duration_s=duration_s,
        )


class ShiftThenSample(_CompositeOperator):
    """Shift the EPG configuration orders, sample, then wait.

    The EPG order shift precedes the ADC, which samples the refocused
    coherence from previously excited pathways.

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

    dephasing_rad : float, default=None
        Phase dispersion in radians across a voxel for one EPG order.

    Examples
    --------
    >>> from blochsim.operators import ShiftThenSample
    >>> ShiftThenSample(duration_s=0.005).duration_s
    0.005
    """

    def __init__(
        self,
        phase_rad: Any = 0.0,
        *,
        duration_s: Any = 0.0,
        role: AdcRole = AdcRole.SINGLE,
        is_echo: bool = True,
        dephasing_rad: float | None = None,
    ):
        super().__init__(
            ShiftOrder(dephasing_rad=dephasing_rad),
            Sample(phase_rad, role=role, is_echo=is_echo),
            Wait(duration_s),
            duration_s=duration_s,
        )


class SampleThenSpoil(_CompositeOperator):
    """Sample the transverse magnetization, apply ideal spoiling and wait.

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

    Examples
    --------
    >>> from blochsim.operators import SampleThenSpoil
    >>> SampleThenSpoil(duration_s=0.005).duration_s
    0.005
    """

    def __init__(
        self,
        phase_rad: Any = 0.0,
        *,
        duration_s: Any = 0.0,
        role: AdcRole = AdcRole.SINGLE,
        is_echo: bool = True,
    ):
        super().__init__(
            Sample(phase_rad, role=role, is_echo=is_echo),
            SpoilTransverse(),
            Wait(duration_s),
            duration_s=duration_s,
        )


class SampleEchoCenter(_CompositeOperator):
    """Sample a spin echo at its centre, followed by a wait.

    The readout itself applies no EPG order shift; the refocusing modules
    specify the crusher gradients.

    Parameters
    ----------
    phase_rad : float or torch.Tensor, default=0.0
        Demodulation phase, in radians.
    duration_s : float or torch.Tensor, default=0.0
        Echo spacing remaining after the sample, in seconds.
    role : AdcRole, default=AdcRole.ECHO_CENTER
        ADC role; imported descriptions retain their supplied role.
    is_echo : bool, default=True
        Whether the sample is at the k-space origin.

    Examples
    --------
    >>> from blochsim.operators import SampleEchoCenter
    >>> SampleEchoCenter(duration_s=0.005).duration_s
    0.005
    """

    def __init__(
        self,
        phase_rad: Any = 0.0,
        *,
        duration_s: Any = 0.0,
        role: AdcRole = AdcRole.ECHO_CENTER,
        is_echo: bool = True,
    ):
        super().__init__(
            Sample(phase_rad, role=role, is_echo=is_echo),
            Wait(duration_s),
            duration_s=duration_s,
        )
