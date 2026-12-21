"""A pulse played off the spins it acts on, through the fused kernels.

An event's frequency is where the scanner plays the pulse. A spin it is not
tuned to sees the field turn in the transverse plane as the pulse plays, so
what the pulse does to it is a rotation about a field tilted towards ``z``:
by the Rabi formula for a rectangle, by the Fourier transform of the envelope
for a small tip, and -- far enough off -- by almost nothing but the
Bloch-Siegert phase. A selective pulse played off resonance is the same pulse
selecting another slice, which is how a multi-slice sequence leaves the slice
it simulates alone.

The pulse of no duration that the shipped operators play is the exception:
it has no bandwidth to be played off, so its frequency reaches the semisolid
lineshape and nothing else.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from blochsim import EPGModel
from blochsim.operators import (
    Excitation,
    OffResonancePulse,
    Sample,
    SpoilTransverse,
    Wait,
)
from blochsim.sequence._accelerators import _wants_a_table, event_carriers
from blochsim.sequence._description import ideal_rf_definition, rf_definition
from blochsim.sequence._simulation import EpgEngine, TissueProperties
from blochsim.sequence._transition import dynamic_pair, transition_table

DWELL_S = 1e-6
RECTANGLE_S = 2e-3

# Relaxation slow enough that nothing but the rotation moves the magnetization.
FROZEN = {"T1": 1e9, "T2": 1e9}


def _rectangle(duration_s: float = RECTANGLE_S, definition_id: int = 1):
    return rf_definition(
        np.ones(int(round(duration_s / DWELL_S))),
        dwell_s=DWELL_S,
        definition_id=definition_id,
    )


def _sinc(bandwidth_hz: float, definition_id: int = 1):
    """A Hann-windowed sinc of four zero crossings across ``bandwidth_hz``."""
    duration_s = 4.0 / bandwidth_hz
    samples = int(round(duration_s / DWELL_S))
    grid = np.linspace(-2.0, 2.0, samples)
    envelope = np.sinc(grid) * (0.5 + 0.5 * np.cos(np.pi * grid / 2.0))
    return rf_definition(
        envelope,
        dwell_s=DWELL_S,
        bandwidth_hz=bandwidth_hz,
        definition_id=definition_id,
    )


def _playing(definition):
    """A protocol whose definition 1 is ``definition`` beside the ideal pulse."""

    class Playing(EPGModel):
        _rf_definitions = {0: ideal_rf_definition(), 1: definition}
        states = 1

        def layout(self, **protocol):
            raise NotImplementedError("imported or internal test model")

    return Playing


def _longitudinal_after(definition, flip_rad, offset_hz):
    """``Mz`` after the pulse, signed: spoiled, then read by a 90 degree pulse.

    Divided by the reading of a sequence that plays the pulse at no flip, so
    the sign the readout's phase carries cancels.
    """

    class Probe(_playing(definition)):
        def layout(self, *, flip, offset):
            return [
                OffResonancePulse(flip, _definition_id=1, offset_hz=offset),
                SpoilTransverse(),
                Excitation(torch.pi / 2),
                Sample(),
            ]

    after = Probe(flip=flip_rad, offset=offset_hz)(**FROZEN)
    untouched = Probe(flip=0.0, offset=offset_hz)(**FROZEN)
    return float((after / untouched).real.reshape(-1)[0])


@pytest.mark.parametrize(
    ("flip_deg", "offset_hz"),
    [(90.0, 0.0), (90.0, 300.0), (90.0, -300.0), (540.0, 500.0), (720.0, 4.0e3)],
    ids=["on-resonance", "above", "below", "many-turns", "far-off"],
)
def test_an_off_resonant_rectangle_turns_by_the_rabi_formula(flip_deg, offset_hz):
    """``Mz = 1 - 2 (w1 / W)^2 sin^2(W tau / 2)``, ``W^2 = w1^2 + (2 pi df)^2``."""
    flip = math.radians(flip_deg)
    nutation = flip / RECTANGLE_S
    effective = math.hypot(nutation, 2.0 * math.pi * offset_hz)
    rabi = (
        1.0
        - 2.0
        * (nutation / effective) ** 2
        * math.sin(0.5 * effective * RECTANGLE_S) ** 2
    )

    assert _longitudinal_after(_rectangle(), flip, offset_hz) == pytest.approx(
        rabi, abs=2e-5
    )


@pytest.mark.parametrize("offset_hz", [4.0e3, -4.0e3, 8.0e3])
def test_a_far_off_resonant_pulse_leaves_the_bloch_siegert_phase(offset_hz):
    """Transverse spins shift away from the pulse by ``w1^2 / (2 dw)``.

    Over a rectangle that is a phase of ``w1^2 tau / (4 pi df)``, positive for
    a pulse above the spins in this package's sense of the phase, to first
    order in ``w1 / dw`` -- here 1/16, so the next order is well inside the
    tolerance.
    """
    duration_s = 4e-3
    nutation = 2.0 * math.pi * 250.0

    class Probe(_playing(_rectangle(duration_s))):
        def layout(self, *, flip, offset):
            return [
                Excitation(torch.pi / 2),
                Sample(),
                OffResonancePulse(flip, _definition_id=1, offset_hz=offset),
                Sample(),
            ]

    before, after = Probe(flip=nutation * duration_s, offset=offset_hz)(
        **FROZEN
    ).reshape(-1)
    expected = nutation**2 * duration_s / (4.0 * math.pi * offset_hz)

    assert float(torch.angle(after / before)) == pytest.approx(expected, rel=5e-3)
    assert float(after.abs()) == pytest.approx(float(before.abs()), abs=1e-3)


@pytest.mark.parametrize("offset_hz", [0.0, 300.0, 700.0, -1.1e3, 2.5e3])
def test_a_small_tip_off_resonance_is_the_fourier_transform_of_the_envelope(
    offset_hz,
):
    """``|Mxy(df)| = flip |W(df)| / |W(0)|`` for a small tip.

    ``W`` is the envelope's spectrum, taken here from the samples the
    definition stores, so a shaped pulse's response across offsets is pinned
    to its own waveform rather than to a table of the same integration.
    """
    bandwidth_hz = 2.0e3
    definition = _sinc(bandwidth_hz)
    flip = math.radians(2.0)

    class Probe(_playing(definition)):
        def layout(self, *, flip, offset):
            return [
                OffResonancePulse(flip, _definition_id=1, offset_hz=offset),
                Sample(),
            ]

    signal = Probe(flip=flip, offset=offset_hz)(**FROZEN)
    envelope = definition.combined_envelope()
    times_s = (np.arange(envelope.size) + 0.5) * DWELL_S
    spectrum = abs(np.sum(envelope * np.exp(-2j * np.pi * offset_hz * times_s)))
    expected = flip * spectrum / abs(np.sum(envelope))

    assert float(signal.abs().reshape(-1)[0]) == pytest.approx(expected, abs=2e-5)


def test_other_slices_leave_the_simulated_slice_alone():
    """A slice four thicknesses away is outside the passband.

    The sequence excites the voxel's slice by 30 degrees, spoils, plays a 90
    degree pulse in each of two other slices, and excites its own slice again.
    Every pulse is played under the slice-select gradient at the frequency
    that gradient puts at its slice, and the simulated slice sits 10 mm off
    the isocentre, so the voxel is found from the frequencies alone. Left
    alone, the voxel reads ``sin(30) cos(30)`` the second time.
    """
    bandwidth_hz = 2.0e3
    gradient_hz_per_m = bandwidth_hz / 5e-3  # a 5 mm slice
    centre_m, spacing_m = 10e-3, 20e-3

    class Interleaved(_playing(_sinc(bandwidth_hz))):
        def layout(self):
            alpha = math.radians(30.0)
            gap = Wait(1e-3)
            parts = [
                OffResonancePulse(alpha, _definition_id=1),
                Sample(),
                SpoilTransverse(),
                gap,
            ]
            parts += [
                OffResonancePulse(torch.pi / 2, _definition_id=1),
                SpoilTransverse(),
                gap,
            ]
            parts += [
                OffResonancePulse(torch.pi / 2, _definition_id=1),
                SpoilTransverse(),
                gap,
            ]
            return [*parts, OffResonancePulse(alpha, _definition_id=1), Sample()]

    simulator = Interleaved()
    description = simulator._describe()
    slices = iter([centre_m, centre_m + spacing_m, centre_m - spacing_m, centre_m])
    events = []
    for event in description.events:
        if event.type.name == "RF":
            frequency = gradient_hz_per_m * next(slices)
            params = list(event.params)
            params[4], params[6] = frequency, gradient_hz_per_m
            event = replace(event, params=tuple(params))
        events.append(event)
    played = replace(description, events=tuple(events))

    assert event_carriers(played)[: len(events)] == tuple(
        0.0
        if event.type.name != "RF"
        else round(float(event.rf_frequency_hz) - gradient_hz_per_m * centre_m, 3)
        for event in events
    )
    first, second = (
        EpgEngine()
        .simulate(played, TissueProperties(t1_ms=1e9, t2_ms=1e9), nstates=1)
        .signal.reshape(-1)
    )
    alpha = math.radians(30.0)

    assert float(first.abs()) == pytest.approx(math.sin(alpha), abs=1e-4)
    assert float(second.abs()) == pytest.approx(
        math.sin(alpha) * math.cos(alpha), abs=2e-3
    )


def test_an_off_centre_slice_replayed_through_the_handlers_is_still_excited():
    """The handlers take no gradient, so they are handed the offset from the voxel.

    A single slice 10 mm off the isocentre is played at the frequency its
    gradient puts there, and replaying it through a protocol's handlers must
    simulate the voxel in that slice: the same signal as the slice at the
    centre.
    """
    bandwidth_hz = 2.0e3
    gradient_hz_per_m = bandwidth_hz / 5e-3

    class Single(_playing(_sinc(bandwidth_hz))):
        def layout(self):
            return [OffResonancePulse(math.radians(30.0), _definition_id=1), Sample()]

    description = Single()._describe()

    def at(centre_m):
        events = []
        for event in description.events:
            if event.type.name == "RF":
                params = list(event.params)
                params[4] = gradient_hz_per_m * centre_m
                params[6] = gradient_hz_per_m
                event = replace(event, params=tuple(params))
            events.append(event)
        return replace(description, events=tuple(events))

    centred = Single(_description=at(0.0))(**FROZEN)
    shifted = Single(_description=at(10e-3))(**FROZEN)

    assert float(centred.abs().reshape(-1)[0]) == pytest.approx(0.5, abs=1e-4)
    assert torch.allclose(shifted, centred, atol=1e-6)


def test_the_pulse_of_no_duration_ignores_its_frequency():
    """An instantaneous pulse is on resonance with everything."""

    class Instant(_playing(_rectangle())):
        def layout(self, *, offset):
            return [
                OffResonancePulse(torch.pi / 3, _definition_id=0, offset_hz=offset),
                Sample(),
            ]

    on = Instant(offset=0.0)(**FROZEN)
    off = Instant(offset=5e3)(**FROZEN)

    assert torch.allclose(on, off)
    assert not _wants_a_table(Instant(offset=5e3)._describe(offset=5e3), None)


def test_a_hard_pulse_off_resonance_asks_for_a_table():
    class Hard(_playing(_rectangle())):
        def layout(self, *, offset):
            return [
                OffResonancePulse(torch.pi / 3, _definition_id=1, offset_hz=offset),
                Sample(),
            ]

    assert not _wants_a_table(Hard(offset=0.0)._describe(offset=0.0), None)
    assert _wants_a_table(Hard(offset=1e3)._describe(offset=1e3), None)


def test_a_per_voxel_pair_turns_off_resonance_as_the_table_does():
    """The dynamic path takes the carrier the table path takes."""
    definition = _sinc(2.0e3)
    flip = torch.tensor(1.2, dtype=torch.float64)
    table = transition_table(
        definition, torch.zeros(1), bins=257, theta_max=2.0, carrier_hz=900.0
    )
    a_table, b_table = table.at(torch.tensor(0), flip)
    a_pair, b_pair = dynamic_pair(
        definition,
        torch.ones(1, 1, dtype=torch.complex128),
        flip=flip,
        carrier_hz=900.0,
    )

    assert complex(a_pair[0]) == pytest.approx(complex(a_table), abs=1e-6)
    assert complex(b_pair[0]) == pytest.approx(complex(b_table), abs=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_card_reads_each_offset_the_host_reads():
    """Rows per shape and offset, on a grid extended past one turn, on the card.

    A saturation pulse of many turns at two offsets, a sinc excitation on
    resonance and one a slice away, across voxels whose transmit field scales
    every flip.
    """

    class Mixed(EPGModel):
        _rf_definitions = {
            0: ideal_rf_definition(),
            1: _rectangle(),
            2: _sinc(2000.0, 2),
        }
        states = 4

        def layout(self):
            many = math.radians(600.0)
            return [
                OffResonancePulse(many, _definition_id=1, offset_hz=1.5e3),
                SpoilTransverse(),
                Wait(2e-3),
                OffResonancePulse(many, _definition_id=1, offset_hz=-3e3),
                SpoilTransverse(),
                Wait(2e-3),
                OffResonancePulse(math.radians(40.0, _definition_id=2), offset_hz=8e3),
                Wait(1e-3),
                OffResonancePulse(math.radians(40.0), _definition_id=2),
                Sample(),
            ]

    description = Mixed()._describe()
    tissue = TissueProperties(
        t1_ms=torch.tensor([800.0, 1400.0, 1000.0]),
        t2_ms=torch.tensor([45.0, 120.0, 80.0]),
        b1=torch.tensor([0.8, 1.0, 1.25]),
    )

    def run(device):
        return (
            EpgEngine()
            .simulate(description, tissue, nstates=4, device=device)
            .signal.cpu()
        )

    host = run("cpu")
    card = run("cuda")

    assert (host - card).abs().max() < 1e-4 * host.abs().max()


def test_a_stated_slice_position_simulates_that_slice():
    """Two slices 20 mm apart are excited in turn; the voxel answers to its own.

    Every pulse is played under the slice-select gradient at the frequency
    that gradient puts at its slice. Left to the first excitation the voxel
    sits in the first slice; stated, it sits in the second, and the same
    stream reads ``sin(30)`` at the other readout.
    """
    bandwidth_hz = 2.0e3
    gradient_hz_per_m = bandwidth_hz / 5e-3

    class Two(_playing(_sinc(bandwidth_hz))):
        def layout(self):
            alpha = math.radians(30.0)
            return [
                OffResonancePulse(alpha, _definition_id=1),
                Sample(),
                SpoilTransverse(),
                Wait(1e-3),
                OffResonancePulse(alpha, _definition_id=1),
                Sample(),
            ]

    description = Two()._describe()
    slices = iter([0.0, 20e-3])
    events = []
    for event in description.events:
        if event.type.name == "RF":
            params = list(event.params)
            params[4] = gradient_hz_per_m * next(slices)
            params[6] = gradient_hz_per_m
            event = replace(event, params=tuple(params))
        events.append(event)
    played = replace(description, events=tuple(events))

    def readouts(stream):
        return (
            EpgEngine()
            .simulate(stream, TissueProperties(t1_ms=1e9, t2_ms=1e9), nstates=1)
            .signal.abs()
            .reshape(-1)
            .tolist()
        )

    assert readouts(played) == pytest.approx([0.5, 0.0], abs=1e-4)
    second = replace(played, slice_position_m=20e-3)
    assert readouts(second) == pytest.approx([0.0, 0.5], abs=1e-4)

    replayed = Two(_description=played, slice_position_m=20e-3)(**FROZEN)
    assert replayed.abs().reshape(-1).tolist() == pytest.approx([0.0, 0.5], abs=1e-4)
