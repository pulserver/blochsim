"""Backend-independent description of an MR sequence state machine."""

from __future__ import annotations

__all__ = [
    "AdcRole",
    "EventAction",
    "EventType",
    "RfDefinition",
    "RfMode",
    "RfShape",
    "RfUse",
    "SequenceDescription",
    "SequenceEvent",
    "ShimDefinition",
    "decompress_shape",
    "ideal_rf_definition",
]

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import IntEnum, IntFlag
from typing import Any

import numpy as np
import torch

# ``np.trapz`` was renamed to ``np.trapezoid`` in NumPy 2.0.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


class EventType(IntEnum):
    """Kind of a state-machine event, in the numbering of Pulserver SEQDESC streams.

    Examples
    --------
    >>> from blochsim.sequence._description import EventType
    >>> EventType.RF.name
    'RF'
    """

    WAIT = 0
    RF = 1
    ADC = 2


class EventAction(IntFlag):
    """EPG gradient and spoiling actions associated with an event.

    Sequence-family-specific interpretation of RF and ADC events supplies
    gradient actions to the EPG simulation. Pulseq waveforms alone do not label
    gradients as crushers, phase encoding or spoilers.

    ``CRUSH_BEFORE`` and ``CRUSH_AFTER`` specify configuration-order shifts either
    side of a refocusing pulse. ``SHIFT_AFTER`` indicates an order shift after
    an ADC event; ``SPOIL_AFTER`` explicitly removes all transverse coherence.
    These are bit flags, using the same encoding in sequence descriptions and
    packed event buffers.

    Examples
    --------
    >>> from blochsim.sequence._description import EventAction
    >>> EventAction.SPOIL_AFTER.name
    'SPOIL_AFTER'
    >>> int(EventAction.CRUSH_BEFORE | EventAction.CRUSH_AFTER)
    3
    """

    NONE = 0
    CRUSH_BEFORE = 1
    CRUSH_AFTER = 2
    SPOIL_AFTER = 8
    SHIFT_AFTER = 16


class RfMode(IntEnum):
    """RF rotation evaluation mode.

    The three modes are mutually exclusive. ``INSTANT`` represents a rotation
    by a flip angle and phase. ``PROFILED`` interpolates a precomputed rotation
    table over slice position and flip angle. ``DYNAMIC`` computes the composite
    rotation for individual voxels when distinct channel waveforms cannot be
    represented by a single complex transmit sensitivity.

    Examples
    --------
    >>> from blochsim.sequence._description import RfMode
    >>> RfMode.INSTANT.name
    'INSTANT'
    """

    INSTANT = 0
    PROFILED = 1
    DYNAMIC = 2


class RfUse(IntEnum):
    """RF-use tags defined by Pulseq.

    The enumeration includes all supported Pulseq tags, irrespective of which
    tags the built-in operators generate.

    Examples
    --------
    >>> from blochsim.sequence._description import RfUse
    >>> RfUse.REFOCUSING.name
    'REFOCUSING'
    """

    UNKNOWN = 0
    EXCITATION = 1
    REFOCUSING = 2
    INVERSION = 3
    SATURATION = 4
    PREPARATION = 5
    OTHER = 6


class AdcRole(IntEnum):
    """ADC event roles within an echo.

    ``NON_ACQUIRED`` identifies an unsampled window; ``SINGLE`` identifies
    an echo acquired with one event. For multi-event echoes, ``ECHO_CENTER``
    identifies the central event and ``NON_CENTER`` identifies the others.

    Examples
    --------
    >>> from blochsim.operators import AdcRole
    >>> AdcRole.ECHO_CENTER.name
    'ECHO_CENTER'
    """

    NON_ACQUIRED = 0
    SINGLE = 1
    ECHO_CENTER = 2
    NON_CENTER = 3


@dataclass(frozen=True)
class SequenceEvent:
    """One wait, RF or ADC event in an EPG sequence description.

    Payload entries may be tensors, so the sequence can represent differentiable
    flip angles, phases and timing parameters.

    Attributes
    ----------
    type : EventType
        Whether this is a wait, an RF pulse or an ADC.
    timestamp_us : float or torch.Tensor
        Event timestamp in microseconds, relative to the start of the sequence description.
    params : tuple
        Event-type-specific payload. Access individual fields using the named
        properties.
    action : EventAction
        Gradient-induced EPG shifts before or after refocusing, or shifts and
        ideal spoiling after an ADC event.
    block_duration_us : float, optional
        Duration of a Pulseq block without RF or ADC, when available. Not
        used by the native engine, which integrates between event timestamps.

    Examples
    --------
    >>> from blochsim.models import FSEModel
    >>> description = FSEModel()._describe(flip=[150.0] * 4, ESP=5.0)
    >>> event = description.events[0]
    >>> event.type.name, event.timestamp_us
    ('RF', 0.0)
    """

    type: EventType
    timestamp_us: Any
    params: tuple[Any, ...] = ()
    action: EventAction = EventAction.NONE
    block_duration_us: float | None = None
    # Operator-local resources are resolved before packing or execution.
    _waveform: tuple | None = field(default=None, repr=False, compare=False)
    _shim: Any = field(default=None, repr=False, compare=False)
    _slice_samples: Any = field(default=None, repr=False, compare=False)
    _spectral_absorption: bool = False
    _order_dephasing_rad: float | None = None

    @classmethod
    def wait(
        cls, timestamp_us: Any, *, block_duration_us: float | None = None
    ) -> SequenceEvent:
        """Create an event that only marks a time.

        Parameters
        ----------
        timestamp_us : float or torch.Tensor
            Time of the event, in microseconds from the start of the stream.
        block_duration_us : float, default=None
            Duration of the originating Pulseq block, in microseconds.

        Returns
        -------
        SequenceEvent
            A ``WAIT`` event with no payload and no gradient action.
        """
        return cls(EventType.WAIT, timestamp_us, block_duration_us=block_duration_us)

    @classmethod
    def rf(
        cls,
        timestamp_us: Any,
        definition_id: int,
        use: RfUse,
        amplitude_hz: Any,
        phase_rad: Any = 0.0,
        frequency_hz: Any = 0.0,
        shim_id: int = 0,
        slice_select_gradient_hz_per_m: Any = 0.0,
        action: EventAction = EventAction.NONE,
    ) -> SequenceEvent:
        """Create an RF event in the Pulserver SEQDESC field order.

        Parameters
        ----------
        timestamp_us : float or torch.Tensor
            Time of the pulse, in microseconds from the start of the stream.
        definition_id : int
            ID of the :class:`~blochsim.sequence.RfDefinition`; default resources
            use 0 for an ideal pulse.
        use : RfUse
            Pulseq RF-use tag selecting the model's RF event handler.
        amplitude_hz : float or torch.Tensor
            Amplitude in the definition's normalization: the flip angle in rad for
            definitions built here and for Pulseq files.
        phase_rad : float or torch.Tensor, default=0.0
            Phase offset, in radians.
        frequency_hz : float or torch.Tensor, default=0.0
            Offset from the centre frequency, in Hz, read under a slice-select gradient
            against the frequency at the simulated voxel.
        shim_id : int, default=0
            Key of the :class:`ShimDefinition` driving the channels; 0 for none.
        slice_select_gradient_hz_per_m : float or torch.Tensor, default=0.0
            Slice-select gradient applied during the RF pulse, in Hz/m.
        action : EventAction, default=EventAction.NONE
            EPG gradient action associated with the event.

        Returns
        -------
        SequenceEvent
            An ``RF`` event.
        """
        return cls(
            EventType.RF,
            timestamp_us,
            (
                definition_id,
                use,
                amplitude_hz,
                phase_rad,
                frequency_hz,
                shim_id,
                slice_select_gradient_hz_per_m,
            ),
            action,
        )

    @classmethod
    def adc(
        cls,
        timestamp_us: Any,
        role: AdcRole = AdcRole.SINGLE,
        phase_rad: Any = 0.0,
        *,
        is_echo: bool = True,
        action: EventAction = EventAction.NONE,
    ) -> SequenceEvent:
        """Create an ADC event in the Pulserver SEQDESC field order.

        Parameters
        ----------
        timestamp_us : float or torch.Tensor
            Time of the sample, in microseconds from the start of the stream.
        role : AdcRole, default=AdcRole.SINGLE
            Role of the sample among the events of one echo.
        phase_rad : float or torch.Tensor, default=0.0
            Demodulation phase, in radians.
        is_echo : bool, default=True
            Whether the sample is at the k-space origin.
        action : EventAction, default=EventAction.NONE
            EPG gradient action applied after the sample.

        Returns
        -------
        SequenceEvent
            An ``ADC`` event.
        """
        return cls(EventType.ADC, timestamp_us, (role, phase_rad, int(is_echo)), action)

    @property
    def rf_definition_id(self) -> int:
        """ID of the RF waveform definition (RF events)."""
        self._require(EventType.RF)
        return int(self.params[0])

    @property
    def rf_use(self) -> RfUse:
        """Pulseq RF-use tag (RF events)."""
        self._require(EventType.RF)
        return RfUse(int(self.params[1]))

    @property
    def rf_amplitude_hz(self) -> Any:
        """RF amplitude scale in the definition's normalization (RF events).

        For an RF definition normalized by :func:`rf_definition` or the Pulseq
        reader, its absolute value equals the nominal flip angle in radians.
        """
        self._require(EventType.RF)
        return self.params[2]

    @property
    def rf_phase_rad(self) -> Any:
        """Phase offset, in radians (RF events)."""
        self._require(EventType.RF)
        return self.params[3]

    @property
    def rf_frequency_hz(self) -> Any:
        """Frequency offset, in Hz (RF events)."""
        self._require(EventType.RF)
        return self.params[4]

    @property
    def rf_shim_id(self) -> int:
        """Key of the transmit shim, 0 for none (RF events)."""
        self._require(EventType.RF)
        return int(self.params[5])

    @property
    def slice_select_gradient_hz_per_m(self) -> Any:
        """Slice-select gradient during the RF pulse, in Hz/m (RF events)."""
        self._require(EventType.RF)
        return self.params[6]

    @property
    def adc_role(self) -> AdcRole:
        """Role of the sample among the events of one echo (ADC events)."""
        self._require(EventType.ADC)
        return AdcRole(int(self.params[0]))

    @property
    def adc_phase_rad(self) -> Any:
        """Demodulation phase, in radians (ADC events)."""
        self._require(EventType.ADC)
        return self.params[1]

    @property
    def is_echo(self) -> bool:
        """Echo-centre flag (ADC events), indicating a sample at the k-space origin."""
        self._require(EventType.ADC)
        return bool(int(self.params[2]))

    def _require(self, expected: EventType) -> None:
        if self.type is not expected:
            raise AttributeError(
                f"{expected.name} payload requested from {self.type.name} event"
            )


@dataclass(frozen=True)
class RfShape:
    """One Pulseq derivative/run-length encoded shape.

    Attributes
    ----------
    num_uncompressed : int
        How many samples the shape decodes to.
    samples : array-like
        The encoded samples, decoded by :meth:`decompress`.

    Examples
    --------
    >>> import numpy as np
    >>> from blochsim.sequence._description import RfShape
    >>> shape = RfShape(3, np.ones(3))
    """

    num_uncompressed: int
    samples: Any = field(repr=False, compare=False)

    def decompress(self, scale: float = 1.0) -> np.ndarray:
        """Decode the shape.

        Parameters
        ----------
        scale : float, default=1.0
            Factor applied to the decoded samples, e.g. ``2 * pi`` to turn a
            phase in cycles into radians.

        Returns
        -------
        numpy.ndarray
            ``(num_uncompressed,)``, float32.
        """
        return decompress_shape(self.samples, self.num_uncompressed, scale=scale)


@dataclass(frozen=True)
class RfDefinition:
    """RF definition referenced by RF events.

    Attributes
    ----------
    id : int
        ID referenced by an RF event.
    bandwidth_hz : float
        Pulse bandwidth in Hz, used with the nominal slice-select gradient
        to determine off-resonance across the slice.
    num_bands : int
        Number of simultaneously excited slices.
    band_frequency_offsets_hz : tuple of float
        Frequency offset of each band from the centre frequency, in Hz.
    band_bandwidth_hz : float
        The bandwidth of one band.
    total_b1sq_power : float
        Integral of the squared RF envelope amplitude in the definition
        normalization.
    magnitude : RfShape or tuple of RfShape
        The envelope, or one envelope per transmit channel.
    phase : RfShape or tuple of RfShape, default=None
        The phase, matching ``magnitude``. ``None`` for a pulse of constant
        phase.
    time : RfShape, default=None
        Sample times, for a pulse on a non-uniform raster. ``None`` for a
        uniform one.
    gradient : RfShape, default=None
        Slice-select gradient at each sample, relative to the nominal gradient.
        ``None`` indicates a constant gradient.

    Examples
    --------
    >>> import numpy as np
    >>> from blochsim.sequence._description import rf_definition
    >>> pulse = rf_definition(np.ones(100), dwell_s=1e-5)
    >>> pulse.complex_envelope().shape
    (100,)
    """

    id: int
    bandwidth_hz: float
    num_bands: int
    band_frequency_offsets_hz: tuple[float, ...]
    band_bandwidth_hz: float
    total_b1sq_power: float
    magnitude: RfShape | tuple[RfShape, ...]
    phase: RfShape | tuple[RfShape, ...] | None = None
    time: RfShape | None = None
    gradient: RfShape | None = None

    def __post_init__(self) -> None:
        if isinstance(self.magnitude, tuple):
            if not self.magnitude:
                raise ValueError(f"RF definition {self.id} drives no channel")
            if isinstance(self.phase, tuple):
                if len(self.phase) != len(self.magnitude):
                    raise ValueError(
                        f"RF definition {self.id}: {len(self.magnitude)} "
                        f"magnitude channels against {len(self.phase)} phase"
                    )
            elif self.phase is not None:
                raise ValueError(
                    f"RF definition {self.id}: a per-channel magnitude takes a "
                    f"phase per channel, or none"
                )
        elif isinstance(self.phase, tuple):
            raise ValueError(
                f"RF definition {self.id}: a phase per channel takes a "
                f"magnitude per channel"
            )

    @property
    def channel_count(self) -> int:
        """The number of transmit channel waveforms in the RF definition."""
        return len(self.magnitude) if isinstance(self.magnitude, tuple) else 1

    def channel_envelopes(self) -> np.ndarray:
        """Return the normalized complex envelope per channel.

        The phase shapes are in cycles and are converted to radians.

        Returns
        -------
        numpy.ndarray
            ``(channels, samples)``, complex.

        Raises
        ------
        ValueError
            If the magnitude and phase, or the channels, differ in length.
        """
        magnitudes = (
            self.magnitude if isinstance(self.magnitude, tuple) else (self.magnitude,)
        )
        if isinstance(self.phase, tuple):
            phases: tuple[RfShape | None, ...] = self.phase
        else:
            phases = (self.phase,) * len(magnitudes)
        channels = []
        for magnitude_shape, phase_shape in zip(magnitudes, phases, strict=False):
            magnitude = magnitude_shape.decompress()
            if phase_shape is None:
                channels.append(magnitude.astype(np.complex64))
                continue
            phase = phase_shape.decompress(scale=2.0 * np.pi)
            if phase.size != magnitude.size:
                raise ValueError(
                    f"RF definition {self.id}: magnitude/phase size mismatch"
                )
            channels.append(magnitude * np.exp(1j * phase))
        widths = {channel.size for channel in channels}
        if len(widths) > 1:
            raise ValueError(
                f"RF definition {self.id}: channels of {sorted(widths)} samples"
            )
        return np.stack(channels)

    def complex_envelope(self) -> np.ndarray:
        """Return the normalized complex RF envelope.

        The envelope has shape ``(samples,)`` for a single RF waveform or
        ``(channels, samples)`` for independent transmit-channel waveforms.

        Returns
        -------
        numpy.ndarray
            Complex envelope, normalized as by :func:`rf_definition`.

        Examples
        --------
        >>> import numpy as np
        >>> from blochsim.sequence._description import rf_definition
        >>> rf_definition(np.ones(100), dwell_s=1e-5).complex_envelope().shape
        (100,)
        """
        channels = self.channel_envelopes()
        return channels[0] if self.channel_count == 1 else channels

    def combined_envelope(self) -> np.ndarray:
        """Return the total RF envelope for unit sensitivity on each transmit channel.

        The sum over channels has shape ``(samples,)``. It is the reference
        waveform used to define the nominal flip angle, RF integral and semisolid
        pool saturation.

        Returns
        -------
        numpy.ndarray
            Complex envelope, normalized as by :func:`rf_definition`.

        Examples
        --------
        >>> import numpy as np
        >>> from blochsim.sequence._description import rf_definition
        >>> rf_definition(np.ones(100), dwell_s=1e-5).combined_envelope().shape
        (100,)
        """
        return self.channel_envelopes().sum(axis=0)

    def gradient_waveform(self) -> np.ndarray | None:
        """Return the normalized slice-select gradient waveform.

        The gradient is relative to the nominal gradient associated with
        ``bandwidth_hz``. A value of one corresponds to a constant nominal gradient.
        For a position expressed in slice thicknesses, the frequency offset during
        sample s is ``bandwidth_hz * position * g[s]`` in Hz.

        Returns
        -------
        numpy.ndarray or None
            Relative gradient of shape ``(samples,)``, or ``None`` for a constant
            nominal gradient.

        Raises
        ------
        ValueError
            If the gradient and the envelope disagree on how many samples the
            pulse has.
        """
        if self.gradient is None:
            return None
        waveform = self.gradient.decompress()
        samples = self.channel_envelopes().shape[1]
        if waveform.size != samples:
            raise ValueError(
                f"RF definition {self.id}: the gradient carries "
                f"{waveform.size} samples and the pulse {samples}"
            )
        return waveform

    def sample_durations(self, *, rf_raster_time_s: float = 1e-6) -> np.ndarray:
        """Return the sample dwell times in seconds.

        For a nonuniform raster, the implied duration of an interior sample is the
        mean of the adjacent time differences. The first and last samples use
        the adjacent interval. If explicit times are absent, all samples use
        ``rf_raster_time_s``. Pulse integration treats the field as constant over
        each dwell.

        Parameters
        ----------
        rf_raster_time_s : float, default=1e-6
            RF raster that the sample times are counted in, in seconds.

        Returns
        -------
        numpy.ndarray
            ``(samples,)``, float64, in seconds.

        Raises
        ------
        ValueError
            If the declared times and the envelope disagree on how many
            samples the pulse has, or the times do not advance.
        """
        samples = int(self.channel_envelopes().shape[1])
        if self.time is None or samples < 2:
            return np.full(samples, float(rf_raster_time_s), dtype=np.float64)
        time_s = self.time.decompress(scale=rf_raster_time_s).astype(np.float64)
        if time_s.size != samples:
            raise ValueError(
                f"RF definition {self.id}: {time_s.size} sample times against "
                f"{samples} samples"
            )
        if not np.all(np.diff(time_s) > 0.0):
            raise ValueError(
                f"RF definition {self.id}: the sample times do not advance, so "
                f"they do not say how long a sample lasts"
            )
        return np.gradient(time_s)

    def rf_mode(self) -> RfMode:
        """Determine the rotation evaluation mode from the RF waveform.

        The result is cached for each immutable RF definition.

        Returns
        -------
        RfMode
            ``DYNAMIC`` for several transmit channels, ``INSTANT`` for a
            constant envelope without slice selection, else ``PROFILED``.
        """
        cached = getattr(self, "_mode_cache", None)
        if cached is not None:
            return cached
        if self.channel_count > 1:
            mode = RfMode.DYNAMIC
        elif self._turns_about_one_axis():
            mode = RfMode.INSTANT
        else:
            mode = RfMode.PROFILED
        object.__setattr__(self, "_mode_cache", mode)
        return mode

    def is_ideal(self) -> bool:
        """Check whether the definition represents an instantaneous ideal RF pulse.

        The convention in :func:`ideal_rf_definition` encodes the nominal flip-angle
        normalization, not a physical pulse duration. An ideal pulse has no
        frequency-selective response and its instantaneous rotation ignores the RF
        carrier offset.

        Returns
        -------
        bool

        Examples
        --------
        >>> from blochsim.sequence._description import ideal_rf_definition
        >>> ideal_rf_definition().is_ideal()
        True
        """
        cached = getattr(self, "_ideal_cache", None)
        if cached is not None:
            return cached
        ideal = ideal_rf_definition(self.id)
        ideal_time = ideal.time.decompress()
        ideal = (
            self.channel_count == 1
            and self.bandwidth_hz == 0.0
            and self.phase is None
            and self.gradient is None
            and self.time is not None
            and self.time.num_uncompressed == ideal_time.size
            and bool(np.allclose(self.time.decompress(), ideal_time))
            and bool(np.all(self.combined_envelope() == self.combined_envelope()[0]))
        )
        object.__setattr__(self, "_ideal_cache", ideal)
        return ideal

    def _turns_about_one_axis(self) -> bool:
        """Whether a flip angle and a phase already say what this pulse does.

        A rectangle played without slice selection holds its effective field
        fixed for its whole duration, so integrating it lands on the rotation a
        hard pulse performs -- and lands there exactly, where reading a
        tabulated one at a flip between knots would not.
        """
        if self.bandwidth_hz != 0.0:
            return False
        envelope = self.combined_envelope()
        if envelope.size < 2:
            return True
        return bool(np.all(envelope == envelope[0]))

    def integral(
        self,
        *,
        rf_raster_time_s: float = 1e-6,
    ) -> complex:
        """Compute the complex time integral of the normalized, combined RF envelope.

        Integrate the waveform by the trapezoidal rule using the RF sample times.
        This integral is independent of the amplitude of individual RF events and
        is cached by raster time.

        Parameters
        ----------
        rf_raster_time_s : float, default=1e-6
            RF raster that the sample times are counted in, in seconds.

        Returns
        -------
        complex
            Integral of the combined envelope over time, in seconds; 0 for a
            single sample.

        Raises
        ------
        ValueError
            If the declared times and the envelope differ in length.
        """
        cache = getattr(self, "_integral_cache", None)
        if cache is None:
            cache = {}
            object.__setattr__(self, "_integral_cache", cache)
        elif rf_raster_time_s in cache:
            return cache[rf_raster_time_s]

        envelope = self.combined_envelope()
        if envelope.size < 2:
            cache[rf_raster_time_s] = 0.0j
            return 0.0j
        if self.time is None:
            time_s = (
                np.arange(envelope.size, dtype=np.float64) + 0.5
            ) * rf_raster_time_s
        else:
            time_s = self.time.decompress(scale=rf_raster_time_s).astype(np.float64)
            if time_s.size != envelope.size:
                raise ValueError(
                    f"RF definition {self.id}: envelope/time size mismatch"
                )
        area = complex(_trapezoid(envelope, time_s))
        cache[rf_raster_time_s] = area
        return area

    def saturation(self, *, rf_raster_time_s: float = 1e-6) -> float:
        """Compute the semisolid saturation coefficient per squared nominal flip angle.

        For a normalized RF envelope w(t) and nominal flip angle of one radian,
        the RF field is ``B1(t) = w(t) / (gamma int w dt)``, where gamma is the
        gyromagnetic ratio in radians per second per tesla. Thus the shape-dependent
        coefficient is

        ::

            -pi gamma**2 int |B1|**2 dt = -pi int |w|**2 dt / |int w dt|**2

        Multiply this coefficient by the effective flip angle squared and the
        absorption lineshape at the RF offset to obtain the saturation exponent.
        The coefficient has units of inverse seconds; a zero-area waveform has no
        defined flip-angle normalization and returns zero.

        Parameters
        ----------
        rf_raster_time_s : float, default=1e-6
            RF raster that the sample times are counted in, in seconds.

        Returns
        -------
        float
            Saturation per squared flip angle (rad), before the lineshape at
            the offset; negative or zero.
        """
        cache = getattr(self, "_saturation_cache", None)
        if cache is None:
            cache = {}
            object.__setattr__(self, "_saturation_cache", cache)
        elif rf_raster_time_s in cache:
            return cache[rf_raster_time_s]

        area = abs(self.integral(rf_raster_time_s=rf_raster_time_s))
        envelope = self.combined_envelope()
        if area == 0.0 or envelope.size < 2:
            cache[rf_raster_time_s] = 0.0
            return 0.0
        if self.time is None:
            time_s = (
                np.arange(envelope.size, dtype=np.float64) + 0.5
            ) * rf_raster_time_s
        else:
            time_s = self.time.decompress(scale=rf_raster_time_s).astype(np.float64)
        power = float(_trapezoid(np.abs(envelope) ** 2, time_s))
        value = -np.pi * power / (area * area)
        cache[rf_raster_time_s] = value
        return value

    def flip_angle(
        self,
        amplitude_hz: Any,
        *,
        rf_raster_time_s: float = 1e-6,
    ) -> tuple[Any, Any]:
        """Return ``(flip_rad, integral_phase_rad)`` for one RF occurrence.

        Tensor amplitudes remain tensors, so both reverse- and forward-mode
        automatic differentiation pass through a description unchanged.

        Parameters
        ----------
        amplitude_hz : float or torch.Tensor
            Amplitude scale in the RF definition normalization.
        rf_raster_time_s : float, default=1e-6
            RF raster that the sample times are counted in, in seconds.

        Returns
        -------
        flip_rad : float or torch.Tensor
            Flip angle, ``2 pi |amplitude * integral|``, in radians.
        integral_phase_rad : float or torch.Tensor
            Phase of ``amplitude * integral``, in radians.
        """
        area = self.integral(rf_raster_time_s=rf_raster_time_s)
        try:
            import torch
        except ImportError:  # pragma: no cover - Torch is a required dependency
            torch = None
        if torch is not None and isinstance(amplitude_hz, torch.Tensor):
            # The area is a Python number, so it multiplies a tensor without
            # being made one first. A pulse whose envelope integrates to a real
            # number -- every shape that is symmetric about its centre, which
            # is most of them -- keeps the product real, and a real product is
            # both cheaper per event and the only kind the real-subspace
            # kernels can be handed.
            signed_area = amplitude_hz * (area.real if area.imag == 0.0 else area)
            return 2.0 * torch.pi * torch.abs(signed_area), torch.angle(signed_area)
        signed_area = amplitude_hz * area
        return 2.0 * np.pi * abs(signed_area), np.angle(signed_area)


@dataclass(frozen=True)
class ShimDefinition:
    """Static parallel-transmit shim.

    The complex transmit weights are defined by the channel magnitudes and
    phases and remain constant during the RF pulse.

    Attributes
    ----------
    id : int
        Identifier RF events name the shim by.
    magnitudes : tuple of float
        Weight per transmit channel.
    phases_rad : tuple of float
        Phase per transmit channel, in radians.

    Examples
    --------
    >>> from blochsim.sequence._description import ShimDefinition
    >>> shim = ShimDefinition(1, magnitudes=(1.0, 1.0), phases_rad=(0.0, 1.57))
    """

    id: int
    magnitudes: tuple[float, ...]
    phases_rad: tuple[float, ...]


@dataclass(frozen=True)
class SequenceDescription:
    """Event stream and RF resources for one repetition of a sequence.

    The dephasing per unit length (``crusher_dephasing_rad / voxel_size_m``)
    determines the effect of diffusion and flow on the EPG configuration
    orders. Zero dephasing removes order-dependent diffusion and flow terms.
    The voxel length also determines replacement of magnetization by inflowing
    spins, which requires no gradient. Without a voxel length, velocity has
    no effect.

    ``slice_position_m`` specifies the voxel position along the slice-select
    direction. This sets the local frequency offset of each RF pulse under a
    slice-select gradient, including off-slice pulses. If unspecified, the
    voxel lies in the slice selected by the first excitation that specifies a
    slice-select gradient, or at isocentre when no such excitation is present.

    Attributes
    ----------
    subsequence_index : int
        Index of this subsequence within a multi-part acquisition.
    tr_duration_us : float or torch.Tensor
        Duration of one repetition, in microseconds.
    events : tuple of SequenceEvent
        Events in chronological order.
    rf_definitions : dict
        ``{id: RfDefinition}`` for the pulses the RF events name.
    shim_definitions : dict
        ``{id: ShimDefinition}`` for the shims the RF events name.
    crusher_dephasing_rad : float
        Phase difference across one voxel due to a unit EPG gradient shift, in radians.
    voxel_size_m : float, default=None
        Voxel length along the reference gradient direction, in metres.
    rf_raster_time_s : float
        RF waveform sampling interval, in seconds, used for numerical integration.
    slice_position_m : float, default=None
        Position of the simulated voxel along the slice-select axis, in
        metres.

    Examples
    --------
    >>> from blochsim.models import FSEModel
    >>> description = FSEModel()._describe(flip=[150.0] * 4, ESP=5.0)
    >>> len(description.events)
    13
    """

    subsequence_index: int
    tr_duration_us: Any
    events: tuple[SequenceEvent, ...]
    rf_definitions: dict[int, RfDefinition]
    shim_definitions: dict[int, ShimDefinition] = field(default_factory=dict)
    crusher_dephasing_rad: float = 0.0
    voxel_size_m: float | None = None
    rf_raster_time_s: float = 1e-6
    slice_position_m: float | None = None
    _operator_resources: bool = field(default=False, repr=False, compare=False)

    @classmethod
    def from_operators(
        cls,
        *parts: Any,
        rf_definitions: Mapping[int, RfDefinition] | None = None,
        shim_definitions: Mapping[int, ShimDefinition] | None = None,
        subsequence_index: int = 0,
        crusher_dephasing_rad: float = 0.0,
        voxel_size_m: float | None = None,
        start_s: Any = 0.0,
        slice_position_m: float | None = None,
    ) -> SequenceDescription:
        """Construct a description from timestamped or consecutive sequence modules.

        Parameters
        ----------
        *parts : Operator or tuple
            Operators in play order, or ``(offset_s, operator)`` pairs.
        rf_definitions : mapping, default=None
            ``{id: RfDefinition}``. One ideal pulse under id 0 when not given.
        shim_definitions : mapping, default=None
            ``{id: ShimDefinition}``.
        subsequence_index : int, default=0
            Index of the subsequence within a scan.
        crusher_dephasing_rad : float, default=0.0
            Transverse dephasing across a voxel per crusher, in rad; zero disables
            the order-dependent terms due to diffusion and flow.
        voxel_size_m : float, default=None
            Voxel length along the reference gradient direction, in metres.
        start_s : float or torch.Tensor, default=0.0
            Start time of the first operator, in seconds.
        slice_position_m : float, default=None
            Position of the simulated voxel along the slice-select axis, in
            metres. ``None`` places it in the first excited slice.

        Returns
        -------
        SequenceDescription
            Lasting as long as the operators laid out end to end.
        """
        from ._operators import _arrange_operators

        events, duration_s = _arrange_operators(*parts, start_s=start_s)
        return _resolve_operator_resources(
            cls(
                subsequence_index=subsequence_index,
                tr_duration_us=1e6 * duration_s,
                events=events,
                rf_definitions=dict(
                    {0: ideal_rf_definition()}
                    if rf_definitions is None
                    else rf_definitions
                ),
                shim_definitions=dict(shim_definitions or {}),
                crusher_dephasing_rad=crusher_dephasing_rad,
                voxel_size_m=voxel_size_m,
                slice_position_m=slice_position_m,
            )
        )

    @classmethod
    def from_pulseq(cls, source: Any, **settings: Any) -> SequenceDescription:
        """Read one repetition of a Pulseq sequence.

        Parameters
        ----------
        source : str, pathlib.Path or sequence
            A ``.seq`` file, or an in-memory pypulseq or pypulseqpp
            ``Sequence``.
        **settings
            ``tr_index`` (repetition to read, in ``TRSize`` windows),
            ``subsequence_index``, ``crusher_dephasing_rad``, ``voxel_size_m``.

        Returns
        -------
        SequenceDescription
            One repetition, with events in microseconds from the start of the
            repetition.

        Raises
        ------
        ValueError
            If the file declares no ``TRSize``, ``tr_index`` is out of range,
            or the repetitions differ and none was named.
        """
        from ._pulseq import read_pulseq_description

        return read_pulseq_description(source, **settings)

    def plot(self, axis: Any = None, *, upto_s: float | None = None) -> Any:
        """Plot the events: RF as stems of height equal to the flip, ADC as markers.

        Parameters
        ----------
        axis : matplotlib.axes.Axes, default=None
            Axes to draw on; a new figure when not given.
        upto_s : float, default=None
            Plot events up to this time, in seconds.

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on; time in ms against flip angle in degrees.

        Raises
        ------
        ImportError
            If matplotlib is not installed.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as reason:  # pragma: no cover - depends on the env
            raise ImportError(
                "plotting a description needs matplotlib, which blochsim does "
                "not depend on; pip install matplotlib"
            ) from reason

        axis = plt.subplots()[1] if axis is None else axis
        limit = float("inf") if upto_s is None else upto_s * 1e6
        for event in self.events:
            when = float(event.timestamp_us)
            if when > limit:
                break
            if event.type is EventType.RF:
                axis.vlines(
                    when / 1000.0,
                    0.0,
                    float(event.rf_amplitude_hz) * 180.0 / np.pi,
                    color="crimson",
                    lw=2.5,
                )
            elif event.type is EventType.ADC:
                axis.plot(when / 1000.0, 0.0, "v", color="tab:blue", ms=9)
        axis.plot([], [], color="crimson", lw=2.5, label="RF, height is the flip")
        axis.plot([], [], "v", color="tab:blue", ms=9, label="ADC")
        axis.set(xlabel="time [ms]", ylabel="flip angle [deg]")
        axis.grid(alpha=0.3)
        return axis

    @property
    def adc_events(self) -> tuple[SequenceEvent, ...]:
        """Return ADC events in state-machine order."""
        return tuple(event for event in self.events if event.type is EventType.ADC)


def decompress_shape(
    packed: Any,
    num_uncompressed: int,
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """Decode a Pulseq derivative and run-length encoded shape.

    Parameters
    ----------
    packed : array-like
        Encoded samples; the shape is stored as its differences, with a run
        of equal differences written as the value twice and a repeat count.
    num_uncompressed : int
        Number of samples the shape decodes to. An array of that length is
        taken as already decoded.
    scale : float, default=1.0
        Factor applied to the decoded samples.

    Returns
    -------
    numpy.ndarray
        ``(num_uncompressed,)``, float32.

    Raises
    ------
    ValueError
        If the length is negative, or the encoding is truncated, has an
        invalid repeat count or does not expand to ``num_uncompressed``.
    """
    packed = np.asarray(packed, dtype=np.float32).reshape(-1)
    if num_uncompressed < 0:
        raise ValueError("negative uncompressed shape length")
    if packed.size == num_uncompressed:
        return (packed * scale).astype(np.float32, copy=True)
    if num_uncompressed == 0 and packed.size == 0:
        return np.empty(0, dtype=np.float32)

    delta = np.empty(num_uncompressed, dtype=np.float32)
    source = 0
    target = 0
    while source < packed.size:
        value = packed[source]
        if source + 1 < packed.size and packed[source + 1] == value:
            if source + 2 >= packed.size:
                raise ValueError("truncated Pulseq RLE triplet")
            count_value = float(packed[source + 2]) + 2.0
            count = round(count_value)
            if abs(count_value - count) > 1e-6 or count < 2:
                raise ValueError("invalid Pulseq RLE repeat count")
            if target + count > num_uncompressed:
                raise ValueError("Pulseq RLE shape expands past declared length")
            delta[target : target + count] = value
            target += count
            source += 3
        else:
            if target >= num_uncompressed:
                raise ValueError("Pulseq shape expands past declared length")
            delta[target] = value
            target += 1
            source += 1
    if target != num_uncompressed:
        raise ValueError(
            f"Pulseq shape expanded to {target}, expected {num_uncompressed}"
        )
    return (np.cumsum(delta, dtype=np.float32) * scale).astype(np.float32)


def rf_definition(
    waveform: Any,
    *,
    dwell_s: float,
    bandwidth_hz: float = 0.0,
    definition_id: int = 0,
    band_frequency_offsets_hz: Any = None,
    band_bandwidth_hz: float | None = None,
    rf_raster_time_s: float = 1e-6,
) -> RfDefinition:
    """Construct a normalized RF definition from a sampled complex envelope.

    Rescale the amplitude so that the magnitude of the time integral of the
    combined envelope is 1/(2 pi) seconds. The absolute event amplitude then
    equals the nominal flip angle in radians; the envelope's intrinsic phase
    is retained.

    Parameters
    ----------
    waveform : array-like
        Complex envelope in arbitrary amplitude units, ``(samples,)`` or
        ``(channels, samples)``.
    dwell_s : float
        Sample duration, in seconds.
    bandwidth_hz : float, default=0.0
        Pulse bandwidth, in Hz. Non-zero makes the pulse slice-selective.
    definition_id : int, default=0
        Identifier events name the pulse by.
    band_frequency_offsets_hz : sequence of float, default=None
        Band centres of a multiband pulse, in Hz; one to eight values. ``None``
        is one band at 0 Hz.
    band_bandwidth_hz : float, default=None
        Bandwidth of one band, in Hz. ``None`` is ``bandwidth_hz``.
    rf_raster_time_s : float, default=1e-6
        RF raster the sample times are expressed in, in seconds.

    Returns
    -------
    RfDefinition
        Normalized envelope as magnitude and phase (in cycles) shapes on the
        sample times ``0, dwell_s, 2 dwell_s, ...``.

    Raises
    ------
    ValueError
        If the envelope is empty, ``dwell_s`` or ``rf_raster_time_s`` is not
        positive, the band count is outside one to eight, or the waveform
        integrates to zero.

    Examples
    --------
    >>> import numpy as np
    >>> from blochsim.sequence._description import rf_definition
    >>> pulse = rf_definition(np.hanning(200), dwell_s=1e-5, bandwidth_hz=2000.0)
    >>> pulse.bandwidth_hz
    2000.0
    """
    samples = np.asarray(waveform)
    if samples.ndim == 1:
        samples = samples[None, :]
    if samples.ndim != 2 or samples.size == 0:
        raise ValueError(
            "an RF envelope is (samples,) or (channels, samples), and not empty"
        )
    if not dwell_s > 0.0:
        raise ValueError(f"dwell_s must be positive, not {dwell_s!r}")

    if not rf_raster_time_s > 0.0:
        raise ValueError(f"rf_raster_time_s must be positive, not {rf_raster_time_s!r}")
    count = samples.shape[-1]
    # In units of the raster, which is how a description carries sample times
    # and how a run reads them back.
    times = RfShape(
        count,
        (np.arange(count, dtype=np.float64) * dwell_s / rf_raster_time_s).astype(
            np.float32
        ),
    )

    def shapes(values: np.ndarray) -> Any:
        rows = tuple(RfShape(count, row.astype(np.float32)) for row in values)
        return rows[0] if len(rows) == 1 else rows

    def built(values: np.ndarray, **extra: Any) -> RfDefinition:
        return RfDefinition(
            id=definition_id,
            bandwidth_hz=float(bandwidth_hz),
            num_bands=len(offsets),
            band_frequency_offsets_hz=offsets,
            band_bandwidth_hz=float(
                bandwidth_hz if band_bandwidth_hz is None else band_bandwidth_hz
            ),
            magnitude=shapes(np.abs(values)),
            phase=shapes(np.angle(values) / (2.0 * np.pi)),
            time=times,
            **extra,
        )

    offsets = (
        (0.0,)
        if band_frequency_offsets_hz is None
        else tuple(float(value) for value in band_frequency_offsets_hz)
    )
    if not 1 <= len(offsets) <= 8:
        raise ValueError(
            f"a pulse carries one to eight bands, not {len(offsets)}: that is "
            f"how many a description has room for"
        )
    # Scaled against the integral the definition itself reads, rather than one
    # taken here: the two would have to agree about the quadrature and about
    # what the last sample's duration is, and only one of them decides.
    area = abs(
        built(samples, total_b1sq_power=0.0).integral(rf_raster_time_s=rf_raster_time_s)
    )
    if area <= 0.0:
        raise ValueError(
            "this envelope integrates to nothing, so it has no flip angle to "
            "be read against"
        )
    scaled = samples / (2.0 * np.pi * area)
    return built(scaled, total_b1sq_power=float((np.abs(scaled) ** 2).sum() * dwell_s))


def ideal_rf_definition(definition_id: int = 0) -> RfDefinition:
    """Construct the RF definition for an instantaneous, nonselective rotation.

    The time integral encodes the flip-angle normalization, 1/(2 pi) seconds
    on the default RF raster, rather than a physical pulse duration. The event
    amplitude therefore specifies the nominal flip angle in radians. The
    zero bandwidth identifies this definition as nonselective.

    Parameters
    ----------
    definition_id : int, default=0
        The identifier events name this pulse by.

    Returns
    -------
    RfDefinition
        The ideal hard pulse.

    Examples
    --------
    >>> from blochsim.sequence._description import ideal_rf_definition
    >>> ideal_rf_definition().bandwidth_hz
    0.0
    """
    duration_us = 1e6 / (2.0 * np.pi)
    return RfDefinition(
        id=definition_id,
        bandwidth_hz=0.0,
        num_bands=1,
        band_frequency_offsets_hz=(0.0,),
        band_bandwidth_hz=0.0,
        total_b1sq_power=0.0,
        magnitude=RfShape(2, np.ones(2, dtype=np.float32)),
        time=RfShape(2, np.asarray([0.0, duration_us], dtype=np.float32)),
    )


def _static_rf_envelope(waveform: Any) -> Any:
    if not isinstance(waveform, torch.Tensor):
        return waveform
    if torch._C._functorch.is_functorch_wrapped_tensor(waveform):
        raise ValueError(
            "prepare static RF waveforms outside differentiation; "
            "use SampledRFPulse for differentiable waveform samples"
        )
    # Resource metadata is constant even when a tissue JVP is being evaluated.
    with torch._C._DisableFuncTorch():
        return waveform.detach().cpu().numpy()


def _shim_definition(identifier: int, shim: Any) -> ShimDefinition:
    weights = torch.as_tensor(shim)
    if weights.ndim != 1 or not weights.numel():
        raise ValueError("shim must contain one complex weight per transmit channel")
    if not weights.is_complex():
        weights = torch.complex(
            weights.to(torch.get_default_dtype()),
            torch.zeros_like(weights, dtype=torch.get_default_dtype()),
        )
    return ShimDefinition(identifier, weights.abs(), weights.angle())


def _resolve_operator_resources(
    description: SequenceDescription,
) -> SequenceDescription:
    """Assign private RF resource IDs, using the acquisition's actual raster."""
    dephasing = {
        float(event._order_dephasing_rad)
        for event in description.events
        if event._order_dephasing_rad is not None
    }
    if description.crusher_dephasing_rad:
        dephasing.add(float(description.crusher_dephasing_rad))
    if len(dephasing) > 1:
        raise ValueError("gradient operators require a shared EPG order dephasing")
    if dephasing:
        description = replace(description, crusher_dephasing_rad=next(iter(dephasing)))
    if not any(
        event._waveform is not None or event._shim is not None
        for event in description.events
    ):
        return description
    definitions = dict(description.rf_definitions)
    shims = dict(description.shim_definitions)
    wave_ids = {}
    shim_ids = {}
    events = []
    for event in description.events:
        if event._waveform is None and event._shim is None:
            events.append(event)
            continue
        params = list(event.params)
        if event._waveform is not None:
            waveform, dwell, bandwidth, bands, band_width = event._waveform
            key = (id(waveform), dwell, bandwidth, bands, band_width)
            if key not in wave_ids:
                identifier = max(definitions, default=0) + 1
                definitions[identifier] = rf_definition(
                    _static_rf_envelope(waveform),
                    dwell_s=dwell,
                    bandwidth_hz=bandwidth,
                    band_frequency_offsets_hz=bands,
                    band_bandwidth_hz=band_width,
                    definition_id=identifier,
                    rf_raster_time_s=description.rf_raster_time_s,
                )
                wave_ids[key] = identifier
            params[0] = wave_ids[key]
        if event._shim is not None:
            key = id(event._shim)
            if key not in shim_ids:
                identifier = max(shims, default=0) + 1
                shims[identifier] = _shim_definition(identifier, event._shim)
                shim_ids[key] = identifier
            params[5] = shim_ids[key]
        events.append(replace(event, params=tuple(params), _waveform=None, _shim=None))
    # An ideal inversion is independent of the transmit field.  It has no
    # operator-local shim, but the packed RF stream must refer to a valid row
    # when other pulses use a transmit array.  Only the absent default row of
    # ideal inversions is resolved here; unshimmed physical RF still fails.
    if shim_ids and 0 not in shims:
        first_shim = next(iter(shims))
        events = [
            replace(event, params=(*event.params[:5], first_shim, *event.params[6:]))
            if event.type is EventType.RF
            and event.rf_use is RfUse.INVERSION
            and event.rf_shim_id == 0
            else event
            for event in events
        ]
    return replace(
        description,
        events=tuple(events),
        rf_definitions=definitions,
        shim_definitions=shims,
        _operator_resources=description._operator_resources
        or bool(wave_ids or shim_ids),
    )
