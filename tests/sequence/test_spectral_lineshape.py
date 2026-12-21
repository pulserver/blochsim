"""A semisolid pool absorbing a pulse across the pulse's own spectrum.

A pulse saturates the semisolid pool at ``pi gamma**2 int |B1(nu)|**2
G(f + nu - b0) dnu``: its power spectrum, carried to the frequency it is played
at, read against the super-Lorentzian. Read at the carrier alone, that is the
pulse's energy times ``G(f - b0)``, which is right only while the spectrum is
narrow against the lineshape. Under ``lineshape="spectral"`` a wide pulse is
read across its spectrum instead.

The reference here is that integral taken outside the package: the
super-Lorentzian by adaptive quadrature over orientations, and the spectrum by
a direct Fourier sum over the samples. The bound pool's saturation is
``exp(flip**2 * energy * G)``, so a pulse read across its spectrum must
saturate exactly as the same pulse read at its carrier does once its flip is
scaled by ``sqrt(G_spectral / G_carrier)`` -- which is what the end-to-end
test plays, from a free pool emptied first so that how differently the two
flips turn the free water cannot reach the reading.

The bound pool's T2 sets the lineshape's width: ``G(df; T2) = T2 g(df T2)``.
"""

from __future__ import annotations

import functools
import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from blochsim import EPGModel
from blochsim.operators import (
    Excitation,
    OffResonancePulse,
    Sample,
    SpoilTransverse,
    Wait,
)
from blochsim.sequence._absorption import spectral_lineshape
from blochsim.sequence._accelerators import event_offsets, largest_pulse_offset
from blochsim.sequence._description import ideal_rf_definition, rf_definition
from blochsim.sequence._lineshape import lineshape_reaching
from blochsim.sequence._simulation import EpgEngine, TissueProperties

# Each sample is held for four steps of the 1 us raster.
DWELL_S = 4e-6
RASTER_S = 1e-6
DURATION_S = 4e-3

# Two pools in the range white matter is quoted at, exchanging quickly enough
# for the free water to read the bound pool's saturation 50 ms later.
TWO_POOLS = {
    "T1": 1000.0,
    "T2": 50.0,
    "bound_fraction": 0.2,
    "bound_exchange": 40.0,
    "bound_T1": 1000.0,
}


@functools.cache
def _bands(bands_hz=(0.0,), duration_s=DURATION_S):
    """A Gaussian carrying one copy of itself per band, and its samples.

    One definition per shape, so the tests share its rotation tables.
    """
    samples = int(round(duration_s / DWELL_S))
    time_s = (np.arange(samples) + 0.5) * DWELL_S - 0.5 * duration_s
    envelope = np.exp(-0.5 * (time_s / (duration_s / 6.0)) ** 2) * sum(
        np.exp(-2j * np.pi * band * time_s) for band in bands_hz
    )
    definition = rf_definition(envelope, dwell_s=DWELL_S, definition_id=1)
    return definition, time_s, envelope


def _super_lorentzian(offset_hz: float, bound_t2_s: float = 12e-6) -> float:
    """``int_0^1 sqrt(2/pi) T2 / |3u^2-1| exp(-2 (2 pi df T2 / (3u^2-1))^2) du``."""

    def integrand(u):
        denominator = 3.0 * u * u - 1.0
        return (
            math.sqrt(2.0 / math.pi)
            * bound_t2_s
            / abs(denominator)
            * math.exp(
                -2.0 * (2.0 * math.pi * offset_hz * bound_t2_s / denominator) ** 2
            )
        )

    pole = 1.0 / math.sqrt(3.0)
    return (
        quad(integrand, 0.0, pole, limit=200)[0]
        + quad(integrand, pole, 1.0, limit=200)[0]
    )


def _spectral_read(time_s, envelope, offset_hz, bands_hz, bound_t2_s=12e-6):
    """The lineshape averaged over the pulse's power spectrum, at one offset.

    A component ``exp(-2j pi nu t)`` drives spins ``nu`` above the carrier, so
    the spectrum is the sum with ``exp(+2j pi nu t)``. Each sample is held for
    its dwell, which shapes the spectrum by ``sinc(nu dwell)`` and puts images
    of it far out where the lineshape is nothing; their energy still counts,
    so the average is over the pulse's whole energy, ``int |w|^2 dt``, by
    Parseval. Every band carries its power within 2 kHz of its centre.
    """
    step_hz = 20.0
    nu = np.concatenate(
        [np.arange(band - 2e3, band + 2e3, step_hz) for band in bands_hz]
    )
    spectrum = (envelope[None, :] * np.exp(2j * np.pi * nu[:, None] * time_s)).sum(1)
    power = np.abs(spectrum * DWELL_S * np.sinc(nu * DWELL_S)) ** 2
    energy = float((np.abs(envelope) ** 2).sum() * DWELL_S)
    reached = offset_hz + nu
    grid = np.arange(reached.min() - 100.0, reached.max() + 100.0, 50.0)
    lineshape = np.array([_super_lorentzian(x, bound_t2_s) for x in grid])
    return float((power * np.interp(reached, grid, lineshape)).sum() * step_hz / energy)


def _playing(definition, **settings):
    class Playing(EPGModel):
        _rf_definitions = {0: ideal_rf_definition(), 1: definition}
        states = 1

        def layout(self, **protocol):
            raise NotImplementedError("imported or internal test model")

    return Playing


def _recovered(definition, flip_rad, offset_hz, *, lineshape, **tissue):
    """The free water 50 ms after a pulse saturates the bound pool.

    The free water is emptied first, so it starts the pulse at zero and only
    what it takes back from the bound pool is read.
    """

    class Probe(_playing(definition)):
        def layout(self):
            return [
                Excitation(math.pi / 2),
                SpoilTransverse(),
                OffResonancePulse(
                    flip_rad,
                    _definition_id=1,
                    offset_hz=offset_hz,
                    spectral_absorption=lineshape == "spectral",
                ),
                Wait(50e-3),
                Excitation(math.pi / 2),
                Sample(),
            ]

    signal = Probe()(**{**TWO_POOLS, **tissue})
    return float(signal.abs().reshape(-1)[0])


@pytest.mark.parametrize(
    ("bands_hz", "offset_hz"),
    [((0.0, 7e3), 3e3), ((0.0, -7e3), 10e3), ((0.0, 7e3), -10e3)],
    ids=["above", "below", "mirrored"],
)
def test_a_wide_pulse_reads_the_lineshape_across_its_spectrum(bands_hz, offset_hz):
    """The table a stretch is read from holds the spectral average at every offset."""
    definition, time_s, envelope = _bands(bands_hz)

    class Probe(_playing(definition)):
        def layout(self):
            return [
                OffResonancePulse(
                    math.radians(500.0), _definition_id=1, offset_hz=offset_hz
                ),
                Sample(),
            ]

    description = Probe()._describe()
    reach_hz = largest_pulse_offset(description)
    table, origins = spectral_lineshape(
        description,
        event_offsets(description),
        reach_hz,
        bound_t2_s=12e-6,
        rf_raster_time_s=RASTER_S,
    )
    assert origins is not None
    origin = max(origins)
    for read_at in (offset_hz - 300.0, offset_hz, offset_hz + 250.0):
        expected = _spectral_read(time_s, envelope, read_at, bands_hz)
        got = float(table.at(torch.tensor([origin + read_at], dtype=torch.float64)))
        assert got == pytest.approx(expected, rel=5e-4)


def test_the_pool_is_saturated_by_the_power_its_spectrum_reaches():
    """Read across its spectrum, a dual-band pulse saturates as its scaled carrier.

    Half the power is played 3 kHz off the spins and half 10 kHz off, where
    the lineshape is five times smaller, so the carrier read overstates the
    absorption by two thirds.
    """
    bands_hz = (0.0, 7e3)
    offset_hz = 3e3
    definition, time_s, envelope = _bands(bands_hz)
    scale = _spectral_read(time_s, envelope, offset_hz, bands_hz) / _super_lorentzian(
        offset_hz
    )
    flip = math.radians(600.0)

    spectral = _recovered(definition, flip, offset_hz, lineshape="spectral")
    scaled = _recovered(
        definition, flip * math.sqrt(scale), offset_hz, lineshape="carrier"
    )
    carrier = _recovered(definition, flip, offset_hz, lineshape="carrier")

    assert scale == pytest.approx(0.6, abs=0.05)
    assert spectral == pytest.approx(scaled, rel=5e-4)
    assert abs(carrier / spectral - 1.0) > 0.2


def test_a_narrow_pulse_reads_the_carrier():
    """A 10 ms Gaussian 2 kHz off resonance spreads its power over 100 Hz.

    Its spectral read is the carrier read to well inside the tolerance, so the
    run is handed the carrier table itself and every event reads it from zero.
    """
    definition, _, _ = _bands(duration_s=10e-3)

    class Probe(_playing(definition)):
        def layout(self):
            return [
                OffResonancePulse(math.radians(600.0), _definition_id=1, offset_hz=2e3),
                Sample(),
            ]

    description = Probe()._describe()
    reach_hz = largest_pulse_offset(description)
    table, origins = spectral_lineshape(
        description,
        event_offsets(description),
        reach_hz,
        bound_t2_s=12e-6,
        rf_raster_time_s=RASTER_S,
    )

    assert origins is None
    assert table is lineshape_reaching(reach_hz, bound_t2_s=12e-6)


@pytest.mark.parametrize(
    ("bands_hz", "lineshape"),
    [((0.0,), "carrier"), ((0.0, 7e3), "spectral")],
    ids=["carrier", "spectral"],
)
def test_the_voxel_off_resonance_moves_the_read(bands_hz, lineshape):
    """``G(f - b0)``: a voxel 1.5 kHz above the scanner reads a pulse 3 kHz off as 1.5.

    In a spoiled sequence, where the off-resonance is otherwise applied to the
    samples rather than carried by the states.
    """
    definition, _, _ = _bands(bands_hz)
    flip = math.radians(400.0)

    shifted = _recovered(definition, flip, 3e3, lineshape=lineshape, B0=1.5e3)
    nearer = _recovered(definition, flip, 1.5e3, lineshape=lineshape)
    centred = _recovered(definition, flip, 3e3, lineshape=lineshape)

    assert shifted == pytest.approx(nearer, rel=5e-4)
    assert abs(shifted / centred - 1.0) > 0.1


def test_a_spectral_run_is_differentiable_in_the_off_resonance():
    """The stretch carries its own slope, so the off-resonance gradient is the slope's.

    Compared against a central difference of the same spectral run.
    """
    definition, _, _ = _bands((0.0, 7e3))

    class Probe(_playing(definition)):
        def layout(self):
            return [
                Excitation(math.pi / 2),
                SpoilTransverse(),
                OffResonancePulse(
                    math.radians(600.0),
                    _definition_id=1,
                    offset_hz=3e3,
                    spectral_absorption=True,
                ),
                Wait(50e-3),
                Excitation(math.pi / 2),
                Sample(),
            ]

    probe = Probe()
    b0 = torch.tensor(40.0, dtype=torch.float32, requires_grad=True)
    signal = probe(**TWO_POOLS, B0=b0).abs().sum()
    (gradient,) = torch.autograd.grad(signal, b0)

    step = 20.0
    above = probe(**TWO_POOLS, B0=40.0 + step).abs().sum()
    below = probe(**TWO_POOLS, B0=40.0 - step).abs().sum()
    difference = float((above - below) / (2.0 * step))

    assert abs(difference) > 1e-6
    assert float(gradient) == pytest.approx(difference, rel=2e-2)


def test_the_bound_t2_sets_the_width_of_the_lineshape():
    """``G(df; T2) = T2 g(df T2)``: half the T2 at twice the offset absorbs half.

    So the pulse played twice as far off a pool of half the T2 saturates it as
    the original does once its flip squared is doubled.
    """
    definition, _, _ = _bands()
    flip = math.radians(400.0)

    original = _recovered(definition, flip, 3e3, lineshape="carrier")
    narrowed = _recovered(
        definition,
        flip * math.sqrt(2.0),
        6e3,
        lineshape="carrier",
        bound_T2=0.006,
    )

    assert narrowed == pytest.approx(original, rel=5e-4)
    assert _recovered(definition, flip, 3e3, lineshape="carrier", bound_T2=0.006) != (
        pytest.approx(original, rel=1e-2)
    )


def _engine_run(**tissue):
    definition, _, _ = _bands()

    class Probe(_playing(definition)):
        def layout(self):
            return [
                OffResonancePulse(math.radians(400.0), _definition_id=1, offset_hz=3e3),
                Sample(),
            ]

    return EpgEngine().simulate(
        Probe()._describe(),
        TissueProperties(
            t1_ms=1000.0,
            t2_ms=50.0,
            bound_fraction=0.1,
            bound_exchange_hz=30.0,
            **tissue,
        ),
        nstates=1,
    )


def test_the_bound_t2_takes_one_value_per_run():
    with pytest.raises(ValueError, match="one value across the voxels"):
        _engine_run(t2_bound_ms=torch.tensor([0.010, 0.012]))


def test_the_bound_t2_carries_no_derivative():
    with pytest.raises(ValueError, match="no derivative"):
        _engine_run(t2_bound_ms=torch.tensor(0.012, requires_grad=True))


def test_the_bound_t2_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        _engine_run(t2_bound_ms=0.0)


def test_a_uniform_bound_t2_map_is_one_value():
    assert torch.equal(
        _engine_run(t2_bound_ms=torch.full((3,), 0.012)).signal[0],
        _engine_run().signal,
    )


def test_an_unknown_lineshape_mode_is_refused():
    definition, _, _ = _bands()
    with pytest.raises(TypeError, match="configure RF integration"):
        _playing(definition)(lineshape="voigt")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("exchanging", [False, True], ids=["semisolid", "three-pool"])
def test_the_card_reads_the_stretches_the_host_reads(exchanging):
    """A wide and a narrow pulse, across voxels off resonance, and the gradient.

    The off-resonance moves every read along its stretch, and its gradient is
    the stretch's slope, so both are compared between host and card.
    """
    wide, _, _ = _bands((0.0, 7e3))
    narrow = replace(_bands(duration_s=10e-3)[0], id=2)

    class Mixed(EPGModel):
        _rf_definitions = {0: ideal_rf_definition(), 1: wide, 2: narrow}
        states = 4

        def layout(self):
            return [
                OffResonancePulse(math.radians(600.0), _definition_id=1, offset_hz=3e3),
                SpoilTransverse(),
                Wait(5e-3),
                OffResonancePulse(
                    math.radians(600.0), _definition_id=2, offset_hz=-2e3
                ),
                SpoilTransverse(),
                Wait(5e-3),
                Excitation(math.radians(20.0)),
                Sample(),
            ]

    description = Mixed()._describe()

    def run(device):
        b0 = torch.tensor([-60.0, 0.0, 35.0, 120.0], device=device, requires_grad=True)
        extra = (
            {"pool_b_fraction": 0.1, "pool_b_exchange_hz": 20.0, "t2_pool_b_ms": 15.0}
            if exchanging
            else {}
        )
        tissue = TissueProperties(
            t1_ms=torch.tensor([800.0, 1400.0, 1000.0, 900.0], device=device),
            t2_ms=torch.tensor([45.0, 120.0, 80.0, 60.0], device=device),
            b0_hz=b0,
            bound_fraction=0.15,
            bound_exchange_hz=30.0,
            **extra,
        )
        signal = (
            EpgEngine()
            .simulate(
                description, tissue, nstates=4, device=device, lineshape="spectral"
            )
            .signal
        )
        (gradient,) = torch.autograd.grad(signal.abs().sum(), b0)
        return signal.detach().cpu(), gradient.cpu()

    host, host_gradient = run("cpu")
    card, card_gradient = run("cuda")

    assert (host - card).abs().max() < 1e-4 * host.abs().max()
    assert (host_gradient - card_gradient).abs().max() < (
        1e-3 * host_gradient.abs().max()
    )


def test_a_single_pool_is_untouched_by_every_semisolid_setting():
    """No bound fraction, no semisolid physics, whatever the pulses and settings.

    The free water is still turned by the pulse as it is played off it, but a
    spectral read, a bound T2 that varies across the voxels (refused with a
    pool) and an off-resonance map leave the answer bitwise where the carrier
    read puts it.
    """
    definition, _, _ = _bands((0.0, 7e3))

    class Probe(_playing(definition)):
        def layout(self, *, spectral=False):
            return [
                OffResonancePulse(
                    math.radians(600.0),
                    _definition_id=1,
                    offset_hz=3e3,
                    spectral_absorption=spectral,
                ),
                Wait(5e-3),
                Excitation(math.pi / 6),
                Sample(),
            ]

    free = {"T1": 1000.0, "T2": 50.0, "B0": torch.tensor([0.0, 50.0])}
    carrier = Probe(spectral=False)(**free)
    spectral = Probe(spectral=True)(**free, bound_T2=torch.tensor([0.010, 0.020]))

    assert torch.equal(carrier, spectral)
