"""A description played in two parts, the second from the state the first kept.

The configuration states are the whole of what an EPG run carries from one
event to the next, so a run started from the state another ended in records
what playing the two back to back records. Each test plays one stream whole and
in two parts and holds the samples to each other, on every kernel that keeps
a state: the C++ kernel, the card's tile kernel run on the host, and on a card
its tile and layout kernels.

The stream is built to reach everything a state carries: pulses at phases on
no common axis, so the states fill the plane; gradient shifts between them,
so they climb orders; relaxation and an off-resonance per voxel; and flips
that differ from train to train.
"""

from __future__ import annotations

import math

import pytest
import torch

from blochsim.sequence import (
    AdcRole,
    EpgEngine,
    EventAction,
    EventType,
    ExactSliceProfile,
    RfUse,
    SequenceDescription,
    SequenceEvent,
    TissueProperties,
    _accelerators,
    execution,
    ideal_rf_definition,
    rf_definition,
)

SPACING_US = 4000.0
ORDERS = 24
PULSES = 10
TRAINS = 3


def _flips(trains: int = TRAINS) -> torch.Tensor:
    generator = torch.Generator().manual_seed(3)
    return torch.deg2rad(20.0 + 140.0 * torch.rand(trains, PULSES, generator=generator))


def _phases() -> list[float]:
    # A quadratic schedule, as RF spoiling plays: no two pulses share an axis.
    return [math.radians(117.0) * n * (n + 1) / 2 for n in range(PULSES)]


#: Where each pulse's readout and its two shifts sit, as fractions of the spacing.
_READOUT, _SHIFTS = 0.2, (0.5, 0.8)


def _events(
    flips: torch.Tensor, pulses: range, definition: int = 0
) -> list[SequenceEvent]:
    """The events of the given pulses, each with its readout and shifts.

    An event's interval is the one before it, and a run ends at its last
    event, so a part after the first is timed from the last event of the part
    before: its first pulse waits out the gap the two parts share.
    """
    phases = _phases()
    origin = (pulses.start - 1 + _SHIFTS[-1]) * SPACING_US if pulses.start else 0.0
    events = []
    for pulse in pulses:
        at = pulse * SPACING_US - origin
        events += [
            SequenceEvent.rf(
                at, definition, RfUse.UNKNOWN, flips[..., pulse], phases[pulse]
            ),
            SequenceEvent.adc(
                at + _READOUT * SPACING_US, AdcRole.SINGLE, phases[pulse]
            ),
            *(
                SequenceEvent(
                    EventType.WAIT, at + shift * SPACING_US, (), EventAction.SHIFT_AFTER
                )
                for shift in _SHIFTS
            ),
        ]
    return events


def _described(
    flips: torch.Tensor, pulses: range, swept: bool = False
) -> SequenceDescription:
    """The stream's pulses, ideal ones, or a chirp the kernels turn through its table."""
    events = _events(flips, pulses, int(swept))
    definitions = {0: ideal_rf_definition()}
    if swept:
        sweep = torch.linspace(-1.0, 1.0, 64, dtype=torch.float64)
        definitions[1] = rf_definition(
            (200.0 * torch.exp(8j * sweep**2)).numpy(),
            dwell_s=1e-5,
            bandwidth_hz=1.0,
            definition_id=1,
        )
    return SequenceDescription(
        subsequence_index=0,
        tr_duration_us=float(events[-1].timestamp_us),
        events=tuple(events),
        rf_definitions=definitions,
    )


def _tissue(device: str = "cpu") -> TissueProperties:
    def put(*values: float) -> torch.Tensor:
        return torch.tensor(values, device=device)

    return TissueProperties(
        t1_ms=put(300.0, 800.0, 1200.0, 2000.0),
        t2_ms=put(40.0, 80.0, 100.0, 300.0),
        b0_hz=put(0.0, 7.0, -13.0, 25.0),
        b1=put(1.0, 0.9, 1.1, 0.95),
    )


def _whole_and_parts(split: int, device: str = "cpu") -> tuple[torch.Tensor, ...]:
    """Samples of the stream whole, kept-state whole, and in two parts."""
    flips = _flips().to(device)
    tissue = _tissue(device)
    engine = EpgEngine()
    run = dict(nstates=ORDERS, device=device)
    plain = engine.simulate(_described(flips, range(PULSES)), tissue, **run).signal
    whole = engine.simulate(
        _described(flips, range(PULSES)), tissue, return_state=True, **run
    )
    first = engine.simulate(
        _described(flips, range(split)), tissue, return_state=True, **run
    )
    second = engine.simulate(
        _described(flips, range(split, PULSES)),
        tissue,
        initial_state=first.state,
        return_state=True,
        **run,
    )
    parts = torch.cat([first.signal, second.signal], dim=-1)
    return plain, whole.signal, parts, whole.state, second.state


def _tolerance(reference: torch.Tensor) -> dict[str, float]:
    return dict(rtol=0.0, atol=2e-6 * float(reference.abs().max()))


@pytest.mark.parametrize("split", [1, 4, 9])
def test_two_parts_record_what_one_records(split: int) -> None:
    plain, whole, parts, whole_state, final_state = _whole_and_parts(split)
    assert parts.shape == whole.shape == (TRAINS, 4, PULSES)
    assert float(whole.abs().amin(dim=-1).max()) > 0.05, "the readouts record nothing"
    torch.testing.assert_close(parts, whole, **_tolerance(whole))
    torch.testing.assert_close(final_state, whole_state, **_tolerance(whole_state))
    # Keeping a state plays the off-resonance in the states, where a run that
    # keeps none may apply it to the samples; the two are the same physics.
    torch.testing.assert_close(whole, plain, rtol=0.0, atol=1e-5)


def test_a_state_is_trains_voxels_and_three_planes_of_orders() -> None:
    *_, state, _ = _whole_and_parts(4)
    assert state.shape == (TRAINS, 4, 3, ORDERS)
    assert state.dtype == torch.complex64
    # Z0 of a voxel with no RF history is equilibrium; F- at order 0 is the
    # conjugate of F+ there.
    torch.testing.assert_close(state[:, :, 1, 0], state[:, :, 0, 0].conj())


def test_parents_index_the_trains_a_state_continues() -> None:
    """Train ``p`` of a prefix continues as every train that names it.

    The prefix plays two trains; three children continue them as (1, 0, 1),
    and each child is held to its parent's whole stream with its own suffix.
    """
    split = 4
    engine = EpgEngine()
    tissue = _tissue()
    run = dict(nstates=ORDERS)
    flips = _flips(2)
    prefix = engine.simulate(
        _described(flips, range(split)), tissue, return_state=True, **run
    )
    parents = torch.tensor([1, 0, 1])
    children = _flips(3)
    children[:, :split] = flips[parents, :split]
    continued = engine.simulate(
        _described(children, range(split, PULSES)),
        tissue,
        initial_state=prefix.state[parents],
        **run,
    )
    whole = engine.simulate(_described(children, range(PULSES)), tissue, **run)
    torch.testing.assert_close(
        continued.signal, whole.signal[..., split:], **_tolerance(whole.signal)
    )


def test_one_train_of_state_starts_every_train() -> None:
    split = 4
    engine = EpgEngine()
    tissue = _tissue()
    run = dict(nstates=ORDERS)
    flips = _flips(TRAINS)
    flips[:, :split] = flips[:1, :split]
    prefix = engine.simulate(
        _described(flips[:1], range(split)), tissue, return_state=True, **run
    )
    assert prefix.state.shape[0] == 1
    continued = engine.simulate(
        _described(flips, range(split, PULSES)),
        tissue,
        initial_state=prefix.state,
        **run,
    )
    whole = engine.simulate(_described(flips, range(PULSES)), tissue, **run)
    torch.testing.assert_close(
        continued.signal, whole.signal[..., split:], **_tolerance(whole.signal)
    )


def test_parts_at_the_default_orders_record_what_the_whole_records() -> None:
    """The default orders of the parts are those of the whole, not of the first part."""
    split = 4
    engine = EpgEngine()
    tissue = _tissue()
    flips = _flips()
    first = _described(flips, range(split))
    second = _described(flips, range(split, PULSES))
    whole = _described(flips, range(PULSES))
    nstates = engine.default_nstates(first, second)
    assert nstates == engine.default_nstates(whole) > engine.default_nstates(first)
    kept = engine.simulate(first, tissue, nstates=nstates, return_state=True)
    rest = engine.simulate(second, tissue, initial_state=kept.state)
    reference = engine.simulate(whole, tissue).signal
    torch.testing.assert_close(
        torch.cat([kept.signal, rest.signal], dim=-1),
        reference,
        **_tolerance(reference),
    )


def test_the_card_tile_kernel_on_the_host_continues_alike() -> None:
    """The tile kernel the card compiles, run on the host, against the C++ one."""
    pytest.importorskip("blochsim._gpu_host", reason="the host build is Linux only")
    from blochsim.sequence import _epg_gpu
    from blochsim.sequence._accelerators import _pack_events
    from blochsim.sequence._simulation import _prepare_tissue

    split = 4
    flips = _flips()
    tissue = _tissue()
    prepared, _, _ = _prepare_tissue(tissue, None)
    prepared = tuple(value.float().contiguous() for value in prepared)

    def packed(pulses: range):
        return _pack_events(
            _described(flips, pulses),
            repetitions=1,
            record="all",
            device=torch.device("cpu"),
            rf_raster_time_s=1e-6,
        )

    def played(pulses: range, initial=None, final=None) -> torch.Tensor:
        events = packed(pulses)
        return _epg_gpu.simulate(
            prepared,
            events.buffers,
            state_count=ORDERS,
            output_count=events.output_count,
            initial_state=initial,
            final_state=final,
        )

    voxels = prepared[0].numel()
    whole_state = torch.empty(TRAINS, voxels, 3, 2, ORDERS)
    whole = played(range(PULSES), final=whole_state)
    kept = torch.empty_like(whole_state)
    first = played(range(split), final=kept)
    second = played(range(split, PULSES), initial=kept)
    torch.testing.assert_close(
        torch.cat([first, second], dim=-1), whole, **_tolerance(whole)
    )
    # The host tile kernel keeps the planes the C++ kernel keeps.
    reference = EpgEngine().simulate(
        _described(flips, range(PULSES)), tissue, nstates=ORDERS, return_state=True
    )
    torch.testing.assert_close(
        torch.view_as_complex(whole_state.movedim(-2, -1).contiguous()),
        reference.state,
        **_tolerance(reference.state),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("layouts", [True, False], ids=["layout", "tile"])
def test_the_card_continues_alike(layouts: bool) -> None:
    from contextlib import nullcontext

    from blochsim._gpu_launch import generic_kernels

    with nullcontext() if layouts else generic_kernels():
        _, whole, parts, whole_state, final_state = _whole_and_parts(4, "cuda")
    torch.testing.assert_close(parts, whole, **_tolerance(whole))
    torch.testing.assert_close(final_state, whole_state, **_tolerance(whole_state))
    _, host, _, host_state, _ = _whole_and_parts(4)
    torch.testing.assert_close(whole.cpu(), host, rtol=0.0, atol=1e-5)
    torch.testing.assert_close(whole_state.cpu(), host_state, rtol=0.0, atol=1e-5)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA is unavailable"
            ),
        ),
    ],
)
def test_a_shaped_pulse_turns_a_carried_state_through_its_table(device: str) -> None:
    split = 4
    engine = EpgEngine()
    tissue = _tissue(device)
    flips = _flips().to(device)
    run = dict(
        nstates=ORDERS,
        device=device,
        across_slice=ExactSliceProfile(points=torch.zeros(1), theta_max=2 * math.pi),
    )
    whole = engine.simulate(_described(flips, range(PULSES), True), tissue, **run)
    first = engine.simulate(
        _described(flips, range(split), True), tissue, return_state=True, **run
    )
    second = engine.simulate(
        _described(flips, range(split, PULSES), True),
        tissue,
        initial_state=first.state,
        **run,
    )
    plain = engine.simulate(_described(flips, range(PULSES)), tissue, **run).signal
    assert float((whole.signal - plain).abs().max()) > 0.01, "the chirp is a flip"
    torch.testing.assert_close(
        torch.cat([first.signal, second.signal], dim=-1),
        whole.signal,
        **_tolerance(whole.signal),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_a_carried_state_is_cut_into_chunks_with_its_voxels(monkeypatch) -> None:
    voxels, split = 300, 4
    tissue = TissueProperties(
        t1_ms=torch.linspace(300.0, 2000.0, voxels),
        t2_ms=torch.linspace(40.0, 300.0, voxels),
        b0_hz=torch.linspace(-30.0, 30.0, voxels),
    )
    flips = _flips()
    engine = EpgEngine()

    def parts() -> tuple[torch.Tensor, torch.Tensor]:
        first = engine.simulate(
            _described(flips, range(split)),
            tissue,
            nstates=ORDERS,
            return_state=True,
        )
        second = engine.simulate(
            _described(flips, range(split, PULSES)),
            tissue,
            nstates=ORDERS,
            initial_state=first.state,
            return_state=True,
        )
        return torch.cat([first.signal, second.signal], dim=-1), second.state

    with execution("cpu"):
        host, host_state = parts()
    chunks = []
    cutting = _accelerators.in_chunks

    def counted(choice, count, *rest):
        chunks.append(-(-count // choice.chunk))
        return cutting(choice, count, *rest)

    monkeypatch.setattr(_accelerators, "in_chunks", counted)
    with execution("cuda", stream=True, budget_bytes=1 << 16):
        chunked, chunked_state = parts()
    assert min(chunks) > 1, "the voxels fit in one chunk"
    assert chunked.device.type == chunked_state.device.type == "cpu"
    torch.testing.assert_close(chunked, host, rtol=0.0, atol=1e-5)
    torch.testing.assert_close(chunked_state, host_state, rtol=0.0, atol=1e-5)


def test_a_state_is_refused_where_it_cannot_be_carried() -> None:
    engine = EpgEngine()
    flips = _flips()
    description = _described(flips, range(PULSES))
    tissue = _tissue()
    kept = engine.simulate(description, tissue, nstates=ORDERS, return_state=True)
    with pytest.raises(ValueError, match="auto"):
        engine.simulate(description, tissue, repetitions="auto", return_state=True)
    with pytest.raises(ValueError, match="orders"):
        engine.simulate(description, tissue, nstates=8, initial_state=kept.state)
    with pytest.raises(ValueError, match="second pool"):
        engine.simulate(
            description,
            TissueProperties(t1_ms=800.0, t2_ms=80.0, bound_fraction=0.1),
            return_state=True,
        )
    with pytest.raises(ValueError, match="several positions"):
        engine.simulate(
            description,
            tissue,
            across_slice=ExactSliceProfile(points=3),
            return_state=True,
        )
    with pytest.raises(ValueError, match="initial state"):
        engine.simulate(description, tissue, initial_state=kept.state[:, :2])
    t1 = torch.tensor([800.0, 1200.0], requires_grad=True)
    with pytest.raises(RuntimeError, match="no derivative"):
        engine.simulate(
            description, TissueProperties(t1_ms=t1, t2_ms=80.0), return_state=True
        )
    with pytest.raises(RuntimeError, match="no derivative"):
        engine.simulate(
            _described(flips.requires_grad_(), range(PULSES)),
            tissue,
            initial_state=kept.state,
        )
