"""How a semisolid pool absorbs a pulse whose spectrum is wide.

A pulse saturates the semisolid pool at the rate

    pi gamma**2 int |B1(nu)|**2 G(f + nu - b0) dnu

-- its power spectrum, carried to the frequency ``f`` it is played at, read
against the pool's lineshape ``G``. When the spectrum is narrow against the
lineshape, all of it sits at ``f`` and the integral is the pulse's energy
times the *carrier read* ``G(f - b0)``, which is what the kernels compute. A
multiband pulse, or a short one played near resonance, spreads its power where
the lineshape is several times smaller or larger, and the carrier read is then
wrong by as much.

The kernels read one table at ``|frequency - b0|``. A pulse whose spectrum is
wide is given a stretch of that table of its own -- the lineshape averaged over
its power spectrum, laid out around an *origin* past every other stretch --
and its events are played at that origin plus their offset. The read, its
slope in the off-resonance and the Hermite between knots are then the kernels'
own on every path, and nothing they take changes shape: the table is longer
and the frequencies are larger.

The stretch keeps the knot spacing of the carrier table and reaches as far
either side of its origin as the carrier table does from zero, with one knot
to spare at each end, so no read crosses from one stretch into the next.
"""

from __future__ import annotations

__all__ = [
    "SPECTRAL_TOLERANCE",
    "power_spectrum",
    "spectral_lineshape",
]

import math
from typing import Any

import numpy as np
import torch

from ._description import EventType, RfDefinition, RfUse, SequenceDescription
from ._lineshape import OFFSET_MAX_HZ, LineshapeTable, lineshape_reaching

# How far the spectral lineshape may part from the carrier read, at any offset
# the sequence plays the pulse at, before a pulse is given a stretch of its own.
SPECTRAL_TOLERANCE = 0.01

# How far either side of its carrier a spectrum is read. Power past it reads the
# lineshape where it is four decades below its value at resonance, so it is
# counted in the pulse's energy and contributes nothing to its absorption.
SPECTRUM_REACH_HZ = 4.0 * OFFSET_MAX_HZ

# The finest the spectrum is resolved, in Hz, before it is gathered onto bins
# an eighth of a lineshape knot wide.
_FINEST_HZ = 25.0
_BINS_PER_KNOT = 8


def power_spectrum(
    definition: RfDefinition,
    *,
    rf_raster_time_s: float,
    bin_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Where a pulse puts its power, as shares of the whole.

    The spectrum of the definition's combined envelope, played at its carrier:
    a component ``exp(-2j pi nu t)`` of the envelope drives spins ``nu`` above
    the frequency the pulse is played at, as it does in the rotation. Each
    sample is held for its own duration on the RF raster, and the power is
    gathered onto bins ``bin_hz`` wide within :data:`SPECTRUM_REACH_HZ` of the
    carrier. The shares are of the pulse's whole energy, so what falls past the
    reach is missing from their sum rather than spread over the rest.

    Parameters
    ----------
    definition : RfDefinition
        The pulse.
    rf_raster_time_s : float
        The raster its sample times count in, in seconds.
    bin_hz : float
        Width of the bins the power is gathered onto, in Hz.

    Returns
    -------
    tuple of numpy.ndarray
        ``(frequency_hz, share)``: the centre of every bin holding power, and
        the share of the pulse's energy it holds.

    Notes
    -----
    Memoized on the (immutable) definition.
    """
    cache = getattr(definition, "_spectrum_cache", None)
    if cache is None:
        cache = {}
        object.__setattr__(definition, "_spectrum_cache", cache)
    key = (float(rf_raster_time_s), float(bin_hz))
    if key in cache:
        return cache[key]

    raster = float(rf_raster_time_s)
    envelope = np.asarray(definition.combined_envelope(), dtype=np.complex128)
    dwell = definition.sample_durations(rf_raster_time_s=raster)
    held = np.repeat(envelope, np.maximum(1, np.rint(dwell / raster).astype(int)))
    size = 1 << max(
        int(math.ceil(math.log2(max(4 * held.size, 1.0 / (raster * _FINEST_HZ))))),
        1,
    )
    power = np.abs(np.fft.fft(held, size)) ** 2
    total = float(power.sum())
    # numpy's transform puts exp(-2j pi nu t) at -nu.
    frequency_hz = -np.fft.fftfreq(size, raster)
    kept = np.abs(frequency_hz) <= SPECTRUM_REACH_HZ
    which = np.rint(frequency_hz[kept] / bin_hz).astype(np.int64)
    lowest = int(which.min())
    gathered = np.bincount(which - lowest, weights=power[kept])
    occupied = np.flatnonzero(gathered)
    result = (
        (occupied + lowest) * float(bin_hz),
        gathered[occupied] / total if total > 0.0 else gathered[occupied],
    )
    cache[key] = result
    return result


def spectral_lineshape(
    description: SequenceDescription,
    offsets_hz: tuple[float, ...],
    reach_hz: float,
    *,
    bound_t2_s: float,
    rf_raster_time_s: float,
    device: torch.device | str | None = None,
    all_pulses: bool = True,
) -> tuple[LineshapeTable, tuple[float, ...] | None]:
    """The lineshape table a run reads, and where each event reads it.

    A shaped pulse whose spectral lineshape parts from the carrier read by
    more than :data:`SPECTRAL_TOLERANCE` at any offset the sequence plays it
    at is given a stretch of its own; every other pulse reads the carrier
    table at the start. An inversion deposits nothing in the pool and is not
    weighed.

    Parameters
    ----------
    description : SequenceDescription
        The sequence.
    offsets_hz : tuple of float
        Each event's offset from the voxel, in Hz, as
        :func:`~blochsim.sequence._accelerators.event_offsets` gives them.
    reach_hz : float
        The largest ``|offset - b0|`` the run reads the lineshape at, in Hz.
    bound_t2_s : float
        T2 of the semisolid compartment, in seconds.
    rf_raster_time_s : float
        The raster the RF sample times count in, in seconds.
    device : torch.device or str, default=None
        Where the table is laid out.

    Returns
    -------
    tuple
        ``(table, origins_hz)``: the table, and the origin each event's
        frequency is read from, one per event. ``origins_hz`` is ``None``, and
        the table the carrier one, when no pulse needs a stretch of its own.
    """
    cache = getattr(description, "_spectral_cache", None)
    if cache is None:
        cache = {}
        object.__setattr__(description, "_spectral_cache", cache)
    key = (
        tuple(offsets_hz),
        float(reach_hz),
        float(bound_t2_s),
        float(rf_raster_time_s),
        str(torch.device(device) if device is not None else "cpu"),
        all_pulses,
    )
    if key in cache:
        return cache[key]

    carrier = lineshape_reaching(reach_hz, bound_t2_s=bound_t2_s, device=device)
    base = lineshape_reaching(
        reach_hz + SPECTRUM_REACH_HZ, bound_t2_s=bound_t2_s, device="cpu"
    )
    values = base.values.double().numpy()
    slopes = base.slopes.double().numpy()
    step = base.step
    bin_hz = step / _BINS_PER_KNOT

    played: dict[int, list[float]] = {}
    for event, offset in zip(description.events, offsets_hz, strict=True):
        if event.type is not EventType.RF or event.rf_use is RfUse.INVERSION:
            continue
        if not (all_pulses or event._spectral_absorption):
            continue
        definition = description.rf_definitions[event.rf_definition_id]
        if definition.is_ideal():
            continue
        played.setdefault(event.rf_definition_id, []).append(offset)

    wide: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for definition_id, offsets in played.items():
        frequency_hz, share = power_spectrum(
            description.rf_definitions[definition_id],
            rf_raster_time_s=rf_raster_time_s,
            bin_hz=bin_hz,
        )
        at = np.unique(np.asarray(offsets, dtype=np.float64))
        spread, _ = _averaged(values, slopes, step, at, frequency_hz, share)
        read, _ = _hermite(values, slopes, step, at)
        if np.any(np.abs(spread - read) > SPECTRAL_TOLERANCE * np.abs(read)):
            wide[definition_id] = (frequency_hz, share)

    if not wide:
        result = (carrier, None)
        cache[key] = result
        return result

    half = int(math.ceil(reach_hz / step)) + 1
    knots = np.arange(-half, half + 1, dtype=np.float64) * step
    laid_values = [values[: half + 1]]
    laid_slopes = [slopes[: half + 1]]
    origin_of: dict[int, float] = {}
    start = half + 1
    for definition_id, (frequency_hz, share) in wide.items():
        stretch, stretch_slope = _averaged(
            values, slopes, step, knots, frequency_hz, share
        )
        laid_values.append(stretch)
        laid_slopes.append(stretch_slope)
        origin_of[definition_id] = (start + half) * step
        start += 2 * half + 1

    joined_values = np.concatenate(laid_values)
    table = LineshapeTable(
        values=torch.tensor(joined_values, dtype=torch.float32, device=device),
        slopes=torch.tensor(
            np.concatenate(laid_slopes), dtype=torch.float32, device=device
        ),
        offset_max_hz=(joined_values.size - 1) * step,
        cutoff_hz=carrier.cutoff_hz,
    )
    origins = tuple(
        origin_of.get(event.rf_definition_id, 0.0)
        if event.type is EventType.RF and (all_pulses or event._spectral_absorption)
        else 0.0
        for event in description.events
    )
    result = (table, origins)
    cache[key] = result
    return result


def _averaged(
    values: np.ndarray,
    slopes: np.ndarray,
    step: float,
    offsets_hz: np.ndarray,
    frequency_hz: np.ndarray,
    share: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The lineshape averaged over a power spectrum, and its slope, per offset."""
    value = np.empty(offsets_hz.size)
    slope = np.empty(offsets_hz.size)
    for chunk in range(0, offsets_hz.size, 64):
        at = offsets_hz[chunk : chunk + 64, None] + frequency_hz[None, :]
        read, read_slope = _hermite(values, slopes, step, at)
        value[chunk : chunk + 64] = read @ share
        slope[chunk : chunk + 64] = read_slope @ share
    return value, slope


def _hermite(
    values: np.ndarray, slopes: np.ndarray, step: float, offset_hz: Any
) -> tuple[np.ndarray, np.ndarray]:
    """The even lineshape and its slope in the signed offset, by cubic Hermite.

    The read the kernels make, in double precision: the magnitude of the
    offset, clamped to the grid.
    """
    offset_hz = np.asarray(offset_hz, dtype=np.float64)
    bins = values.size
    scaled = np.clip(np.abs(offset_hz) / step, 0.0, bins - 1.0)
    lower = np.minimum(np.floor(scaled), bins - 2.0)
    u = scaled - lower
    index = lower.astype(np.int64)
    near, far = values[index], values[index + 1]
    near_slope, far_slope = slopes[index] * step, slopes[index + 1] * step
    u2 = u * u
    u3 = u2 * u
    value = (
        (2.0 * u3 - 3.0 * u2 + 1.0) * near
        + (u3 - 2.0 * u2 + u) * near_slope
        + (-2.0 * u3 + 3.0 * u2) * far
        + (u3 - u2) * far_slope
    )
    derivative = (
        (6.0 * u2 - 6.0 * u) * near
        + (3.0 * u2 - 4.0 * u + 1.0) * near_slope
        + (-6.0 * u2 + 6.0 * u) * far
        + (3.0 * u2 - 2.0 * u) * far_slope
    ) / step
    return value, np.sign(offset_hz) * derivative
