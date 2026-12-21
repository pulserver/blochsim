"""Differentiable EPG interpreter for sequence descriptions."""

from __future__ import annotations

__all__ = [
    "EpgEngine",
    "SimulationResult",
    "TissueProperties",
]

from dataclasses import dataclass, replace
from typing import Any, Literal

import torch
from torch.autograd.forward_ad import unpack_dual

from ._absorption import spectral_lineshape
from ._accelerators import (
    event_offsets,
    largest_pulse_offset,
    simulate_native,
)
from ._description import (
    EventAction,
    RfMode,
    SequenceDescription,
)
from ._lineshape import BOUND_T2_S, absorption_mode, lineshape_reaching
from ._parameters import (
    POOL_NAMES,
    PROPERTY_NAMES,
    PROPERTY_PARAMETERS,
    SAMPLE_NAMES,
    TISSUE_COUNT,
    TISSUE_NAMES,
    exchange_pool_count,
    features_of,
    wants_bound_pool,
)
from ._transition import SliceProfile, _operator_slice_profile
from ._transmit import shim_rows, transmit_field

RecordMode = Literal["all", "acquired", "echo"]

# What a caller asks for instead of a number of playings, when the sequence is
# to be carried to the state it settles in rather than played a fixed number of
# times.
AUTO = "auto"

# Relaxation times enter every backend as rates ``1000 / T``. A non-positive
# time therefore yields an infinite rate, and zero-duration events (an RF pulse
# at the same timestamp as its neighbour) turn ``inf * 0`` into NaN, which the
# state matrix then propagates to every echo. Air voxels in a measured map are
# routinely exactly zero, so clamp the times to a small positive value: the
# resulting rate is large enough to null the signal over any real interval
# while keeping ``exp(-R * 0) == 1``. Clamping (rather than ``1 / (T + eps)``)
# also keeps the gradient finite, since clamped entries simply stop
# contributing to the backward pass.
MINIMUM_RELAXATION_TIME_MS = 1e-6

# The semisolid pool's T2 a tissue that states none is read with.
BOUND_T2_MS = 1e3 * BOUND_T2_S

# The two tissue buffers a shim gives a row of its own.
_TRANSMIT = frozenset((TISSUE_NAMES.index("b1"), TISSUE_NAMES.index("b1_phase_rad")))

# What every voxel gets a value of whatever else the tissue declares: the two
# relaxation times are the floor of the model rather than a term it switches on.
_ALWAYS_PER_VOXEL = frozenset(("t1_ms", "t2_ms"))

# Features one launch flag carries together, so that a kernel carrying either
# reads every property of both: off-resonance and transmit phase are the one
# ``off_axis`` turn (see ``feature_flags``).
_READ_TOGETHER = (frozenset(("B0", "B1_PHASE")),)

# Which fraction gates each exchanging pool, pool B's first.
_POOL_FRACTIONS = (
    "pool_b_fraction",
    *(name for name in POOL_NAMES if name.endswith("_fraction")),
)

# The tissue buffers the kernels invert into a rate.
_RELAXATION_TIMES = tuple(
    TISSUE_NAMES.index(name)
    for name in ("t1_ms", "t2_ms", "t1_bound_ms", "t1_pool_b_ms", "t2_pool_b_ms")
)


def _absorption_table(
    description: SequenceDescription,
    b0_hz: torch.Tensor,
    device: torch.device | str | None,
    t2_bound_ms: Any,
    *,
    spectral: bool,
    rf_raster_time_s: float,
) -> tuple[Any, tuple[float, ...] | None]:
    """The bound pool's lineshape, reaching as far off centre as this run goes.

    The read is the pulse's frequency less the voxel's own off-resonance, so
    the sequence fixes one half of it and the tissue the other. Sizing the
    table to their sum is what keeps a pulse played far off resonance from
    reading the last knot -- which would saturate the pool by the value at the
    table's edge rather than by the far smaller one out where the pulse is.

    Returns the table and where each event reads it from, as
    :func:`~._absorption.spectral_lineshape` does; a run read at the carrier
    reads every event from zero.
    """
    voxel = float(b0_hz.detach().abs().max()) if b0_hz.numel() else 0.0
    reach_hz = largest_pulse_offset(description) + voxel
    bound_t2_s = _bound_t2_s(t2_bound_ms)
    if spectral or any(event._spectral_absorption for event in description.events):
        return spectral_lineshape(
            description,
            event_offsets(description),
            reach_hz,
            bound_t2_s=bound_t2_s,
            rf_raster_time_s=rf_raster_time_s,
            device=device,
            all_pulses=spectral,
        )
    return lineshape_reaching(reach_hz, bound_t2_s=bound_t2_s, device=device), None


def _bound_t2_s(t2_bound_ms: Any) -> float:
    """The semisolid pool's T2 a run tabulates its lineshape at, in seconds.

    Raises
    ------
        ValueError: if it varies across voxels, carries a derivative, or is
            not positive.
    """
    if _carries_derivative(t2_bound_ms):
        raise ValueError(
            "t2_bound_ms sizes the lineshape table of the whole run, so no "
            "derivative is taken through it"
        )
    values = torch.as_tensor(t2_bound_ms, dtype=torch.float64).reshape(-1)
    if values.numel() == 0 or bool((values != values[0]).any()):
        raise ValueError(
            "t2_bound_ms sizes the lineshape table of the whole run, so it "
            "takes one value across the voxels"
        )
    value = float(values[0])
    if not value > 0.0:
        raise ValueError(f"t2_bound_ms must be positive, not {value}")
    return 1e-3 * value


@dataclass(frozen=True)
class TissueProperties:
    """Tissue and transmit-field parameters for an EPG simulation.

    The values can be scalars or broadcastable arrays. Relaxation times are in
    ms, off-resonance in Hz and apparent diffusion coefficients in µm²/ms.
    Order-dependent diffusion attenuation requires the description to specify
    dephasing geometry. Free water at body temperature has an apparent
    diffusion coefficient of approximately 3 µm²/ms.

    The velocity (m/s) contributes both the phase accumulated by motion through
    an unbalanced gradient and voxel washout. The latter exchanges magnetization
    with unexcited inflowing spins and depends on voxel length, but does not
    require a gradient.

    The transmit amplitude ``b1`` and phase ``b1_phase_rad`` describe the local
    RF field. With parallel-transmit shims, a leading channel axis contains the
    individual channel sensitivities used to form the effective field.

    The semisolid pool, defined by nonzero ``bound_fraction``, exchanges
    longitudinal magnetization with free water at rate ``bound_exchange_hz``.
    Its longitudinal relaxation time is ``t1_bound_ms``. Semisolid transverse
    magnetization is not represented explicitly; ``t2_bound_ms`` sets the
    width of its super-Lorentzian absorption lineshape. This lineshape is
    tabulated for the entire simulation, so this relaxation time must be a
    scalar and cannot be differentiated.

    Pools B through E are optional chemically exchanging pools, each with its
    own transverse and longitudinal magnetization, relaxation times and
    chemical shift relative to free water. Each exchanges with free water,
    not with the other additional pools. A nonzero pool fraction activates the
    corresponding pool; the sum of all additional pool fractions, including
    the semisolid pool, cannot exceed one.

    Reversible dephasing from intravoxel field variation is controlled by
    ``t2_prime_ms``, distinct from the mean voxel off-resonance ``b0_hz``.
    The model uses a Lorentzian frequency distribution to attenuate sampled
    signal by ``exp(-|tau| / T2')``, where tau is the unrefocused evolution
    time; the effect is equivalent to T2* decay for a gradient echo and is
    refocused at a spin echo. This approximation requires the sequence's
    configuration order to track the unrefocused time, as with regular
    dephasing intervals.

    Attributes
    ----------
    t1_ms, t2_ms : float or array-like
        Longitudinal and transverse relaxation times, in milliseconds.
    m0 : float or array-like, default=1.0
        Equilibrium magnetization, as a scaling on the signal.
    b1 : float or array-like, default=1.0
        Transmit efficiency, as a fraction of the prescribed flip angle.
    b1_phase_rad : float or array-like, default=0.0
        Transmit phase, in radians.
    b0_hz : float or array-like, default=0.0
        Off-resonance, in Hz.
    inversion_efficiency : float or array-like, default=1.0
        How much of a perfect inversion an inversion pulse achieves.
    diffusion_um2_per_ms : float or array-like, default=0.0
        Apparent diffusion coefficient. Free water at body temperature is
        about 3.
    velocity_m_per_s : float or array-like, default=0.0
        Spin velocity, in m/s.
    bound_fraction : float or array-like, default=0.0
        Equilibrium fraction of the semisolid macromolecular pool; zero
        excludes this pool from the simulation.
    bound_exchange_hz : float or array-like, default=0.0
        Exchange rate between the bound pool and the free water, in Hz.
    t1_bound_ms : float or array-like, default=1000.0
        Longitudinal relaxation time of the bound pool, in milliseconds.
    t2_bound_ms : float, default=0.012
        Transverse relaxation time of the bound pool, in milliseconds, which
        sets the width of its absorption lineshape. One value per run.
    pool_b_fraction : float or array-like, default=0.0
        Equilibrium fraction of exchanging water pool B; zero excludes it.
    pool_b_exchange_hz : float or array-like, default=0.0
        Exchange rate between that pool and the free water, in Hz.
    t1_pool_b_ms, t2_pool_b_ms : float or array-like
        Its relaxation times, in milliseconds; 1000 and 100 by default.
    pool_b_shift_hz : float or array-like, default=0.0
        Chemical shift relative to free water, in Hz.
    pool_c_fraction, pool_d_fraction, pool_e_fraction : float or array-like, default=0.0
        Equilibrium fractions of additional chemically exchanging pools; a
        zero fraction excludes that pool.
    pool_c_exchange_hz, pool_d_exchange_hz, pool_e_exchange_hz : float or array-like, default=0.0
        Their exchange rates with the free water, in Hz.
    t1_pool_c_ms, t2_pool_c_ms, t1_pool_d_ms, t2_pool_d_ms, t1_pool_e_ms, t2_pool_e_ms : float or array-like
        Their relaxation times, in milliseconds; 1000 and 100 by default.
    pool_c_shift_hz, pool_d_shift_hz, pool_e_shift_hz : float or array-like, default=0.0
        Chemical shifts relative to free water, in Hz.
    t2_prime_ms : float or array-like, default=inf
        Lorentzian intravoxel field spread, as the reciprocal angular half-width in
        ms; ``inf`` is none.

    Examples
    --------
    >>> import torch
    >>> from blochsim.sequence._simulation import TissueProperties
    >>> tissue = TissueProperties(t1_ms=1000.0, t2_ms=torch.linspace(20.0, 200.0, 50))
    """

    t1_ms: Any
    t2_ms: Any
    m0: Any = 1.0
    b1: Any = 1.0
    b1_phase_rad: Any = 0.0
    b0_hz: Any = 0.0
    inversion_efficiency: Any = 1.0
    diffusion_um2_per_ms: Any = 0.0
    velocity_m_per_s: Any = 0.0
    bound_fraction: Any = 0.0
    bound_exchange_hz: Any = 0.0
    t1_bound_ms: Any = 1000.0
    pool_b_fraction: Any = 0.0
    pool_b_exchange_hz: Any = 0.0
    t1_pool_b_ms: Any = 1000.0
    t2_pool_b_ms: Any = 100.0
    pool_b_shift_hz: Any = 0.0
    pool_c_fraction: Any = 0.0
    pool_c_exchange_hz: Any = 0.0
    t1_pool_c_ms: Any = 1000.0
    t2_pool_c_ms: Any = 100.0
    pool_c_shift_hz: Any = 0.0
    pool_d_fraction: Any = 0.0
    pool_d_exchange_hz: Any = 0.0
    t1_pool_d_ms: Any = 1000.0
    t2_pool_d_ms: Any = 100.0
    pool_d_shift_hz: Any = 0.0
    pool_e_fraction: Any = 0.0
    pool_e_exchange_hz: Any = 0.0
    t1_pool_e_ms: Any = 1000.0
    t2_pool_e_ms: Any = 100.0
    pool_e_shift_hz: Any = 0.0
    t2_prime_ms: Any = float("inf")
    t2_bound_ms: Any = BOUND_T2_MS


@dataclass(frozen=True, init=False)
class SimulationResult:
    """Samples and acquisition metadata from an EPG simulation.

    The time, event, repetition and echo index of each signal sample locate
    the recorded ADC event within the simulated sequence.

    Parameters
    ----------
    model : EPGModel
        Event-based model whose raw samples and timing are required.
    record : {"all", "acquired", "echo"}, default=None
        ADC selection, following the model unless explicitly specified.
    repetitions : int or "auto", default=None
        Repetitions to simulate before recording the final one; by default
        use the model's protocol and steady-state policy.
    **values
        Tissue and protocol values for the simulation.

    Attributes
    ----------
    signal : torch.Tensor
        Complex signal, shape ``(..., samples)``.
    time_us : torch.Tensor
        Sample timestamps in microseconds.
    event_index : torch.Tensor
        Event index for each sample.
    repetition : torch.Tensor
        Repetition index for each sample.
    echo : torch.Tensor
        Echo index for each sample within its repetition.

    Examples
    --------
    >>> from blochsim.models import FSEModel
    >>> model = FSEModel(flip=[150.0] * 4, ESP=5.0)
    >>> result = SimulationResult(model, T1=1000.0, T2=80.0)
    >>> result.signal.shape
    torch.Size([4])
    """

    signal: torch.Tensor
    time_us: torch.Tensor
    event_index: torch.Tensor
    repetition: torch.Tensor
    echo: torch.Tensor

    def __init__(
        self,
        model: Any,
        *,
        record: RecordMode | None = None,
        repetitions: int | str | None = None,
        **values: Any,
    ) -> None:
        """Simulate the native ADC samples for an event-based model.

        Parameters
        ----------
        model : EPGModel
            Event-based model whose raw samples and timing are required.
        **values
            Tissue and protocol values for the simulation.
        """
        from .._model import EPGModel

        if not isinstance(model, EPGModel):
            raise TypeError("SimulationResult requires an EPGModel")
        if repetitions is not None:
            values["_repetitions"] = repetitions
        result = model._adc_result(record=record, **values)
        for name in ("signal", "time_us", "event_index", "repetition", "echo"):
            object.__setattr__(self, name, getattr(result, name))

    @classmethod
    def _from_samples(
        cls,
        signal: torch.Tensor,
        time_us: torch.Tensor,
        event_index: torch.Tensor,
        repetition: torch.Tensor,
        echo: torch.Tensor,
    ) -> SimulationResult:
        result = object.__new__(cls)
        for name, value in zip(
            ("signal", "time_us", "event_index", "repetition", "echo"),
            (signal, time_us, event_index, repetition, echo),
            strict=True,
        ):
            object.__setattr__(result, name, value)
        return result


class EpgEngine:
    """Simulate a :class:`SequenceDescription` with the fused EPG kernels.

    This is the low-level interface for an existing event stream, whether
    constructed from operators or imported from a scanner sequence.
    :class:`~blochsim.SignalModel` provides the higher-level signal model interface,
    including protocol and tissue parameter binding, automatic differentiation
    with respect to tissue parameters, and execution policy.

    Examples
    --------
    >>> from blochsim.sequence._simulation import EpgEngine, TissueProperties
    >>> from blochsim.models import FSEModel
    >>> description = FSEModel()._describe(flip=[150.0] * 4, ESP=5.0)
    >>> tissue = TissueProperties(t1_ms=1000.0, t2_ms=80.0)
    >>> EpgEngine().simulate(description, tissue).signal.shape
    torch.Size([4])
    """

    def shifts_per_repetition(self, description: SequenceDescription) -> int:
        """Count the EPG configuration-order shifts in one repetition.

        The count is determined by the dephasing actions associated with the
        sequence events.

        Parameters
        ----------
        description : SequenceDescription
            The sequence.

        Returns
        -------
        int
            Dephasing actions per repetition.

        Examples
        --------
        >>> from blochsim.sequence._simulation import EpgEngine, TissueProperties
        >>> from blochsim.models import FSEModel
        >>> description = FSEModel()._describe(flip=[150.0] * 4, ESP=5.0)
        >>> EpgEngine().shifts_per_repetition(description)
        8
        """
        winding = EventAction.CRUSH_BEFORE | EventAction.CRUSH_AFTER
        winding |= EventAction.SHIFT_AFTER
        return sum(
            bin(int(event.action & winding)).count("1") for event in description.events
        )

    # How many playings the settled route asks for. Five is enough to remove
    # two modes and to compare the two, so a train that arrives on its own and
    # one governed by a single mode -- a spoiled train, a long one, one an
    # inversion resets -- are answered there and never pay for the rest.
    # Thirteen removes six, which is past every sequence measured.
    _SETTLING = (5, 13)

    def _settled(
        self,
        description: SequenceDescription,
        tissue: TissueProperties,
        **run: Any,
    ) -> SimulationResult:
        """Carry the description to the state it settles in.

        A train that winds nothing carries one configuration order, and that
        state is small enough to solve for outright; see :mod:`._fixed_point`.
        Anything else is read off a few playings; see :mod:`._settling`.
        """
        from ._fixed_point import carries_one_order, settled_state
        from ._settling import SETTLED, settled

        if carries_one_order(description):
            once = self.simulate(description, tissue, **{**run, "nstates": 1})
            return SimulationResult._from_samples(
                time_us=once.time_us,
                event_index=once.event_index,
                repetition=once.repetition,
                echo=once.echo,
                signal=settled_state(
                    lambda probed, **extra: (
                        self.simulate(
                            probed, tissue, **{**run, "nstates": 1, **extra}
                        ).signal
                    ),
                    description,
                ),
            )

        result = None
        for playings in self._SETTLING:
            result = self.simulate(
                description, tissue, repetitions=playings, _every=True, **run
            )
            samples = result.signal.shape[-1] // playings
            blocks = result.signal.reshape(
                *result.signal.shape[:-1], playings, samples
            ).movedim(-2, 0)
            limit, residual = settled(blocks)
            if residual < SETTLED or playings == self._SETTLING[-1]:
                break
        assert result is not None
        # The answer stands for one playing rather than for the last of the
        # ones it took, so it is labelled as the first is: a caller reads the
        # echo times of the sequence, not of the settling.
        first = result.repetition == 0
        return SimulationResult._from_samples(
            signal=limit,
            time_us=result.time_us[first],
            event_index=result.event_index[first],
            repetition=result.repetition[first],
            echo=result.echo[first],
        )

    def simulate(
        self,
        description: SequenceDescription,
        tissue: TissueProperties,
        *,
        repetitions: int | str = 1,
        record: RecordMode = "all",
        nstates: int | None = None,
        across_slice: SliceProfile | None = None,
        rf_raster_time_s: float | None = None,
        device: torch.device | str | None = None,
        lineshape: str = "carrier",
        events: Any = None,
        _every: bool = False,
        _receiver: complex = 1.0,
    ) -> SimulationResult:
        """Simulate the event stream and return the selected ADC samples.

        Parameters
        ----------
        description : SequenceDescription
            The event stream of one repetition.
        tissue : TissueProperties
            Tissue and transmit-field properties, broadcast over voxels.
        repetitions : int or "auto", default=1
            Number of repetitions to simulate, recording the final one;
            ``"auto"`` estimates the steady state.
        record : {"all", "acquired", "echo"}, default="all"
            Which ADC events are recorded.
        nstates : int, default=None
            Number of EPG configuration orders retained. ``None`` selects the
            count based on the dephasing actions in the description.
        across_slice : SliceProfile, default=None
            Positions across the slice at which shaped pulses are integrated.
            ``None`` uses the slice centre.
        rf_raster_time_s : float, default=None
            Raster the RF sample times count in, in seconds. ``None`` uses the
            description's own.
        device : str or torch.device, default=None
            Device to run on. ``None`` follows the tissue.
        lineshape : {"carrier", "spectral"}, default="carrier"
            How a semisolid pool absorbs a pulse: at the carrier frequency, or
            across the power spectrum of each wide-band shaped pulse.
        events : object, default=None
            Packed buffers from :func:`pack_description` of this same
            description, reused across calls that change only values.

        Returns
        -------
        SimulationResult
            The recorded signal, ``(..., samples)``, and its sample labels.

        Raises
        ------
        RuntimeError
            If no fused kernel can take this tissue: a device without one, or
            a build without the extension.
        ValueError
            If ``lineshape`` is neither mode, or the tissue's ``t2_bound_ms``
            varies across voxels or carries a derivative.

        Examples
        --------
        >>> from blochsim.sequence._simulation import EpgEngine, TissueProperties
        >>> from blochsim.models import FSEModel
        >>> description = FSEModel()._describe(flip=[150.0] * 4, ESP=5.0)
        >>> tissue = TissueProperties(t1_ms=1000.0, t2_ms=80.0)
        >>> EpgEngine().simulate(description, tissue, repetitions=3).signal.shape
        torch.Size([4])
        """
        lineshape = absorption_mode(lineshape)
        if rf_raster_time_s is None:
            rf_raster_time_s = description.rf_raster_time_s
        if repetitions == AUTO:
            settled = self._settled(
                description,
                tissue,
                record=record,
                nstates=nstates,
                across_slice=across_slice,
                rf_raster_time_s=rf_raster_time_s,
                device=device,
                lineshape=lineshape,
            )
            if _receiver == 1:
                return settled
            return SimulationResult._from_samples(
                settled.signal * _receiver,
                settled.time_us,
                settled.event_index,
                settled.repetition,
                settled.echo,
            )
        repetitions = _as_integer(repetitions, "repetitions")
        if repetitions < 1:
            raise ValueError("repetitions must be positive")
        if record not in {"all", "acquired", "echo"}:
            raise ValueError("record must be 'all', 'acquired', or 'echo'")

        tissue, sensitivities = _dynamic_transmit(tissue, description, device)
        tissue, shims = _resolve_transmit(tissue, description, device)
        features = features_of(tissue)
        # Only a CUDA launch is told which terms it carries: it compiles away
        # the branch that would read a term left out, so those properties need
        # no room per voxel. The host kernels read the value and discard it,
        # which needs one to read.
        declared = features if target_device(tissue, device).type == "cuda" else None
        prepared, output_shape, where = _prepare_tissue(tissue, device, shims, declared)
        (
            t1,
            t2,
            m0,
            b1,
            b1_phase,
            b0,
            inversion_efficiency,
            diffusion,
            velocity,
            _bound_fraction,
            _bound_exchange,
            _t1_bound,
            _pool_b_fraction,
            _pool_b_exchange,
            _t1_pool_b,
            _t2_pool_b,
            _pool_b_shift,
        ) = prepared
        # Prepared only where it was declared: a spread left at its identity
        # has nothing for the signal to carry, and deciding that from what the
        # caller passed spares a reduction over the voxels on every call.
        samples = (
            _prepare_samples(tissue, output_shape, where)
            if "T2_PRIME" in features
            else (None,)
        )
        bound_pool = wants_bound_pool(tissue.bound_fraction)
        pools = exchange_pool_count(tissue)
        exchange_pool = pools > 0
        _within_one_voxel(
            tissue.bound_fraction,
            *(getattr(tissue, name) for name in _POOL_FRACTIONS[:pools]),
        )
        extra_pools = _prepare_pools(tissue, output_shape, where) if pools > 1 else None

        if nstates is None:
            winding = repetitions * self.shifts_per_repetition(description)
            nstates = max(8, min(64, 1 + winding))
        else:
            nstates = _as_integer(nstates, "nstates")
        if nstates < 1:
            raise ValueError("nstates must be positive")

        across_slice = _operator_slice_profile(description, across_slice)
        if across_slice is not None:
            events = None
        absorption, origins = (
            _absorption_table(
                description,
                b0,
                where,
                tissue.t2_bound_ms,
                spectral=lineshape == "spectral",
                rf_raster_time_s=rf_raster_time_s,
            )
            if bound_pool
            else (None, None)
        )
        accelerated = simulate_native(
            description,
            prepared,
            output_shape,
            repetitions=repetitions,
            record=record,
            nstates=nstates,
            slice_profile=across_slice,
            rf_raster_time_s=rf_raster_time_s,
            lineshape=absorption,
            lineshape_origins_hz=origins,
            exchanging=exchange_pool,
            features=features,
            r2_prime_hz=samples[0],
            transmit=sensitivities,
            packed=events,
            record_every=_every,
            pools=pools,
            extra_pools=extra_pools,
            receiver=_receiver,
        )
        if accelerated is None:
            raise RuntimeError(
                f"no fused EPG kernel is available for a tissue on {where}"
            )
        return SimulationResult._from_samples(*accelerated)


# %% private module subroutines


def _dynamic_transmit(
    tissue: TissueProperties,
    description: SequenceDescription,
    device: torch.device | str | None,
) -> tuple[TissueProperties, torch.Tensor | None]:
    """The per-channel sensitivities a dynamically shimmed pulse integrates.

    A pulse whose channels each carry their own waveform does not reduce to a
    flip and a phase, so its rotation is worked out per voxel from the complex
    sensitivities themselves. What is left on the tissue is the magnitude of
    the field a voxel sees when every channel drives unit weight -- which is
    what the flip angle is read against and what a bound pool's saturation
    reads -- and no transmit phase at all, since the rotation already turned by
    it and the kernels would turn by it again.

    Returns the tissue and the sensitivities, or the tissue unchanged and
    ``None`` where no pulse asks for this.

    Raises
    ------
        NotImplementedError: if the sequence also declares a transmit shim.
        ValueError: if the pulses disagree on how many channels they drive, or
            if the transmit maps do not lead with that many.
    """
    widths = {
        definition.channel_count
        for definition in description.rf_definitions.values()
        if definition.rf_mode() is RfMode.DYNAMIC
    }
    if not widths:
        return tissue, None
    if len(widths) > 1:
        raise ValueError(
            f"the sequence's pulses drive {sorted(widths)} channels, and a "
            f"voxel has one set of sensitivities"
        )
    (width,) = widths
    if description.shim_definitions:
        raise NotImplementedError(
            "a pulse driving its own waveform per channel already says how "
            "hard each channel plays; a static shim beside it is a second "
            "answer to the same question"
        )
    resolved = torch.device(
        device
        if device is not None
        else next(
            (
                value.device
                for value in (tissue.b1, tissue.b1_phase_rad)
                if isinstance(value, torch.Tensor)
            ),
            torch.device("cpu"),
        )
    )
    magnitude, phase = torch.broadcast_tensors(
        _as_float_tensor(tissue.b1, resolved),
        _as_float_tensor(tissue.b1_phase_rad, resolved),
    )
    if magnitude.ndim == 0:
        magnitude = magnitude.expand(width, 1)
        phase = phase.expand(width, 1)
    elif magnitude.shape[0] != width:
        raise ValueError(
            f"a pulse driving {width} channels reads a transmit map apiece, "
            f"so b1 leads with {width} and not {magnitude.shape[0]}"
        )
    sensitivities = torch.polar(magnitude, phase).reshape(width, -1).mT.contiguous()
    return (
        replace(
            tissue,
            b1=sensitivities.sum(dim=-1).abs().reshape(magnitude.shape[1:]),
            b1_phase_rad=0.0,
        ),
        sensitivities.to(torch.complex128),
    )


def _resolve_transmit(
    tissue: TissueProperties,
    description: SequenceDescription,
    device: torch.device | str | None,
) -> tuple[TissueProperties, int]:
    """Reduce a transmit array to the field it puts in each voxel per shim.

    Leaves a single-channel sequence exactly as it was, so it reaches the
    kernels through the same buffers and the same arithmetic. Returns the
    tissue alongside how many shim rows its transmit buffers hold.
    """
    if not description.shim_definitions:
        return tissue, 1
    resolved = torch.device(
        device
        if device is not None
        else next(
            (
                value.device
                for value in (tissue.b1, tissue.b1_phase_rad)
                if isinstance(value, torch.Tensor)
            ),
            torch.device("cpu"),
        )
    )
    magnitude, phase = transmit_field(
        description, tissue.b1, tissue.b1_phase_rad, resolved
    )
    return (
        replace(tissue, b1=magnitude, b1_phase_rad=phase),
        max(1, len(shim_rows(description))),
    )


def target_device(
    tissue: TissueProperties, device: torch.device | str | None = None
) -> torch.device:
    """Where a run's per-voxel buffers will live.

    A device named by the caller, otherwise the one the tissue is already on,
    otherwise the host.
    """
    if device is not None:
        return torch.device(device)
    return next(
        (
            getattr(tissue, name).device
            for name in TISSUE_NAMES
            if isinstance(getattr(tissue, name), torch.Tensor)
        ),
        torch.device("cpu"),
    )


def _carries_derivative(value: Any) -> bool:
    """Whether a gradient or a forward direction is to be tracked through this.

    A property the run does not otherwise read still has to be laid out per
    voxel when it is being differentiated, since the pass writes a gradient
    beside every voxel it reads.
    """
    if getattr(value, "requires_grad", False):
        return True
    return isinstance(value, torch.Tensor) and unpack_dual(value).tangent is not None


def _prepare_tissue(
    tissue: TissueProperties,
    device: torch.device | str | None,
    shims: int = 1,
    features: frozenset[str] | None = None,
) -> tuple[tuple[torch.Tensor, ...], torch.Size, torch.device]:
    """The tissue as one flat buffer per property, and how many voxels there are.

    ``features`` names the terms the run carries, as
    :func:`blochsim.sequence._parameters.features_of` reads them off the
    tissue. A property belonging to a term the run leaves out is kept as the
    one value it was given rather than laid out per voxel: the kernels take its
    pointer and the branch that would read it is compiled away. ``None`` is a
    caller who has not declared, and every property is laid out -- which is
    what a kernel given no feature set expects, since it then keeps every term.
    """
    # Broadcast over every property, the ones applied to the samples included:
    # they say how many voxels there are as much as the rest do, even though
    # the buffers handed to the kernels stop short of them.
    values = tuple(getattr(tissue, name) for name in PROPERTY_NAMES)
    device = target_device(tissue, device)
    given = [_as_float_tensor(value, device) for value in values]
    spare = tuple(
        index
        for index, parameter in enumerate(PROPERTY_PARAMETERS)
        if parameter.name not in _ALWAYS_PER_VOXEL
        and not (shims > 1 and index in _TRANSMIT)
    )
    if features is not None:
        for together in _READ_TOGETHER:
            if together & features:
                features = features | together
    unread = frozenset(
        index
        for index in spare
        if features is not None
        and PROPERTY_PARAMETERS[index].feature not in features
        and not _carries_derivative(values[index])
    )

    # A property given as one value can be read at one address by every voxel,
    # which the kernels do by stepping the atom index with a stride of zero.
    # That stride is one number for the whole launch, so it is available only
    # where every optional property is either uniform or unread: with a
    # transmit map beside a scalar density the map has to be stepped through,
    # and the density then has to be there to be stepped through as well.
    def _uniform(index: int) -> bool:
        return (
            given[index].numel() <= 1
            and not _carries_derivative(values[index])
            and features is not None
        )

    narrowed = (
        frozenset(spare)
        if all(index in unread or _uniform(index) for index in spare)
        else unread
    )
    # The transmit buffers may lead with a shim axis, which is not a voxel axis
    # and must stay out of the broadcast that decides how many voxels there are.
    tensors = torch.broadcast_tensors(
        *(
            value[0] if shims > 1 and index in _TRANSMIT else value
            for index, value in enumerate(given)
        )
    )
    shape = tensors[0].shape
    # Broadcasting leaves a scalar property as a stride-0 view. The kernels index
    # raw pointers, so materialize before anyone hands one to them.
    flat = [
        given[index].reshape(-1)[:1].contiguous()
        if index in narrowed
        else given[index].expand(shims, *shape).reshape(-1).contiguous()
        if shims > 1 and index in _TRANSMIT
        else value.reshape(-1).contiguous()
        for index, value in enumerate(tensors)
    ]
    # The relaxation times are the entries used as denominators downstream.
    for index in _RELAXATION_TIMES:
        flat[index] = flat[index].clamp_min(MINIMUM_RELAXATION_TIME_MS)
    return tuple(flat[:TISSUE_COUNT]), shape, device


def _prepare_samples(
    tissue: TissueProperties, shape: torch.Size, device: torch.device
) -> tuple[torch.Tensor, ...]:
    """The rates the sample properties reach the signal as, one per voxel.

    A relaxation time reaches the signal as its reciprocal, inverted here
    rather than at the multiply and clamped first on the same grounds as the
    kernels' own: a time of zero is a decay too fast to see rather than an
    infinity that meets an unrefocused time of zero and produces a NaN.
    """
    return tuple(
        1000.0
        / _as_float_tensor(getattr(tissue, name), device)
        .clamp_min(MINIMUM_RELAXATION_TIME_MS)
        .expand(shape)
        .reshape(-1)
        for name in SAMPLE_NAMES
    )


def _prepare_pools(
    tissue: TissueProperties, shape: torch.Size, device: torch.device
) -> tuple[torch.Tensor, ...]:
    """Pools C to E as one flat buffer per property, laid out per voxel.

    No kernel reads these: they are the table's to form operators from, so
    they are laid out however the tissue's other properties were.
    """
    flat = []
    for name in POOL_NAMES:
        value = _as_float_tensor(getattr(tissue, name), device).expand(shape)
        value = value.reshape(-1).contiguous()
        if name.endswith("_ms"):
            value = value.clamp_min(MINIMUM_RELAXATION_TIME_MS)
        flat.append(value)
    return tuple(flat)


def _as_float_tensor(value: Any, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=torch.float32)
    if isinstance(value, (int, float)):
        # Filled where it lives: a tissue carries some thirty properties left
        # at a plain number, and a copy of each from the host would wait on
        # the device every call.
        return torch.full((), float(value), dtype=torch.float32, device=device)
    return torch.as_tensor(value, dtype=torch.float32, device=device)


def _within_one_voxel(bound_fraction: Any, *pool_fractions: Any) -> None:
    """Refuse fractions that give away more of the voxel than there is.

    The free water is whatever the other pools leave, so their fractions have
    to sum to at most one. Past that the free pool starts at a negative
    magnetization, which every pass afterwards would carry as though it meant
    something.

    Raises
    ------
        ValueError: if the fractions sum past one anywhere.
    """
    total = torch.as_tensor(bound_fraction)
    for fraction in pool_fractions:
        total = total + torch.as_tensor(fraction)
    if bool((total > 1.0).any()):
        raise ValueError(
            "the semisolid and exchanging pool fractions share the voxel with "
            "the free water, so they cannot sum past one"
        )


def _as_integer(value: Any, name: str) -> int:
    tensor = torch.as_tensor(value)
    if tensor.numel() != 1:
        raise ValueError(f"{name} must be scalar")
    return int(tensor.item())
