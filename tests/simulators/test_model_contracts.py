"""What every shipped simulator promises about the names and samples a call takes."""

from __future__ import annotations

import pytest
import torch

from blochsim import Simulator, simulate
from blochsim.sequence import AdcRole
from blochsim.simulators import (
    InversionRecoverySimulator,
    MP2RAGESimulator,
    MPRAGESimulator,
    MultiGradientEchoSimulator,
    SPGRSimulator,
    bSSFPSimulator,
)

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="needs a CUDA device"
        ),
    ),
]


def _mp2rage() -> MP2RAGESimulator:
    return MP2RAGESimulator(
        TI=(700.0, 2500.0),
        flip=(4.0, 5.0),
        TR=7.0,
        TRinv=5000.0,
        nshots=100,
        reference=40,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_mprage_recording_all_returns_every_shot_of_the_train(device) -> None:
    sequence = MPRAGESimulator(TI=500.0, flip=5.0, TR=5.0, nshots=8, reference=3)
    T1 = torch.tensor([800.0, 1400.0], device=device)
    train = sequence.simulate(T1=T1, record="all")
    centre = sequence.simulate(T1=T1)

    assert train.shape == (2, 8)
    torch.testing.assert_close(train[..., 3], centre)


def test_recording_all_keeps_the_mprage_adc_roles() -> None:
    """Which shots are acquired is ``sampled``, not ``record``."""
    sequence = MPRAGESimulator(TI=500.0, flip=5.0, TR=5.0, nshots=8, reference=3)
    readouts = sequence.describe(**sequence.protocol).adc_events

    assert [event.is_echo for event in readouts] == [i == 3 for i in range(8)]
    assert [event.adc_role is AdcRole.SINGLE for event in readouts] == [
        i == 3 for i in range(8)
    ]


@pytest.mark.parametrize("device", DEVICES)
def test_mpnrage_is_mprage_sampling_every_shot_from_the_first(device) -> None:
    """Every shot acquired, ``TI`` to the first excitation, as MPnRAGE plays it."""
    sequence = MPRAGESimulator(
        TI=300.0, flip=6.0, TR=8.0, nshots=33, reference=0, sampled="all"
    )
    T1 = torch.tensor([800.0, 1400.0, 4000.0], device=device)
    readouts = sequence.describe(**sequence.protocol).adc_events
    single = sequence.bind(sampled="reference").simulate(T1=T1)

    assert len(readouts) == 33
    assert len({event.adc_role for event in readouts}) == 1
    assert readouts[0].timestamp_us == pytest.approx(300e3)
    torch.testing.assert_close(sequence.simulate(T1=T1)[..., 0], single)


@pytest.mark.parametrize("nshots", [7, 8])
def test_nshots_counts_every_excitation_of_an_mprage_block(nshots) -> None:
    sequence = MPRAGESimulator(TI=500.0, flip=5.0, TR=5.0, nshots=nshots)
    readouts = sequence.describe(**sequence.protocol).adc_events

    assert len(readouts) == nshots
    assert [event.is_echo for event in readouts].index(True) == nshots // 2


@pytest.mark.parametrize("nshots", [99, 100])
def test_nshots_counts_every_excitation_of_an_mp2rage_block(nshots) -> None:
    protocol = dict(TI=(700.0, 2500.0), flip=4.0, TR=7.0, TRinv=5000.0, nshots=nshots)
    sequence = MP2RAGESimulator(**protocol)
    readouts = sequence.describe(**protocol).adc_events
    flagged = [index for index, event in enumerate(readouts) if event.is_echo]

    assert len(readouts) == 2 * nshots
    assert flagged == [nshots // 2, nshots + nshots // 2]
    T1 = torch.tensor([800.0, 1400.0, 4000.0])
    played = sequence.simulate(T1=T1, record="all")[..., flagged]
    torch.testing.assert_close(
        played, sequence.simulate(T1=T1).to(played.dtype), rtol=1e-4, atol=1e-6
    )


@pytest.mark.parametrize("device", DEVICES)
def test_mp2rage_records_the_same_steady_state_whichever_samples_it_keeps(
    device,
) -> None:
    sequence = _mp2rage()
    T1 = torch.tensor([800.0, 1400.0, 4000.0], device=device)
    closed = sequence.simulate(T1=T1)
    train = sequence.simulate(T1=T1, record="all")

    torch.testing.assert_close(
        train[..., [40, 140]], closed.to(train.dtype), rtol=1e-4, atol=1e-6
    )


def test_mp2rage_with_fixed_repetitions_plays_the_train_in_both_modes() -> None:
    sequence = _mp2rage()
    once = sequence.simulate(T1=4000.0, repetitions=1)
    train = sequence.simulate(T1=4000.0, repetitions=1, record="all")

    torch.testing.assert_close(train[..., [40, 140]], once)


@pytest.mark.parametrize("device", DEVICES)
def test_mp2rage_closed_form_is_the_train_it_stands_for(device) -> None:
    """Flip scaled by B1, and excitation phases the receiver follows."""
    sequence = _mp2rage()
    tissue = {
        "T1": torch.tensor([800.0, 1400.0, 4000.0], device=device),
        "B1": torch.tensor([0.6, 1.0, 1.4], device=device),
    }
    closed = sequence.simulate(**tissue, phases=(10.0, 40.0))
    played = Simulator.evaluate(
        sequence, tissue, **sequence.protocol, phases=(10.0, 40.0), repetitions=30
    )

    torch.testing.assert_close(played, closed.to(played.dtype), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "sequence",
    [
        SPGRSimulator(flip=13.0, TR=10.0, TE=5.0),
        bSSFPSimulator(flip=60.0, TR=10.0, TE=5.0),
    ],
    ids=["SPGR", "bSSFP"],
)
def test_a_closed_form_scales_the_flip_by_b1(sequence, device) -> None:
    tissue = {
        "T1": torch.tensor(1000.0, device=device),
        "T2": torch.tensor(100.0, device=device),
        "T2star": torch.tensor(30.0, device=device),
    }
    tissue = {name: value for name, value in tissue.items() if name in sequence.exposes}
    flip = sequence.protocol["flip"]
    scaled = sequence.simulate(**tissue, B1=0.5)
    halved = sequence.simulate(**tissue, flip=0.5 * flip)

    torch.testing.assert_close(scaled, halved)


def test_a_closed_form_refuses_a_property_it_does_not_model() -> None:
    with pytest.raises(ValueError, match=r"does not model \['B1'\]"):
        InversionRecoverySimulator(TI=[100.0, 500.0], TR=5000.0).simulate(
            T1=1000.0, B1=0.9
        )


@pytest.mark.parametrize(
    "sequence, protocol",
    [
        (SPGRSimulator(flip=13.0, TR=10.0, TE=5.0), ("flip", "TR", "TE")),
        (
            MPRAGESimulator(TI=500.0, flip=5.0, TR=5.0, nshots=8),
            ("TI", "flip", "TR", "nshots", "reference", "sampled", "phases"),
        ),
    ],
    ids=["closed form", "EPG"],
)
def test_variables_name_the_protocol_whichever_way_the_model_is_written(
    sequence, protocol
) -> None:
    assert sequence.variables == protocol


def test_gradient_echo_without_ti_plays_no_inversion_unlike_ti_zero() -> None:
    plain = MultiGradientEchoSimulator(TE=(1.0, 2.0)).simulate(fat_fraction=0.2)
    at_zero = MultiGradientEchoSimulator(TE=(1.0, 2.0), TI=(0.0, 0.0)).simulate(
        T1=900.0, fat_fraction=0.2
    )

    torch.testing.assert_close(at_zero, -plain)


@pytest.mark.parametrize("where", ["constructor", "call"])
def test_gradient_echo_asks_for_t1_with_ti_wherever_ti_is_given(where) -> None:
    sequence = MultiGradientEchoSimulator(TE=(1.0, 2.0))
    if where == "constructor":
        sequence = MultiGradientEchoSimulator(TE=(1.0, 2.0), TI=(20.0, 900.0))
        call = {}
    else:
        call = {"TI": (20.0, 900.0)}
    with pytest.raises(ValueError, match="needs the tissue's T1"):
        sequence.simulate(fat_fraction=0.2, **call)
    assert sequence.simulate(T1=900.0, fat_fraction=0.2, **call).shape == (2,)


def test_gradient_echo_without_ti_refuses_recovery_properties() -> None:
    with pytest.raises(ValueError, match="only with an inversion time"):
        MultiGradientEchoSimulator(TE=(1.0, 2.0)).simulate(T1=900.0)


@pytest.mark.parametrize("execution", ["auto", "cpu"])
@pytest.mark.parametrize(
    "sequence, tissue",
    [
        (
            SPGRSimulator(flip=13.0, TR=10.0, TE=5.0),
            {"T1": 1000.0, "T2star": 30.0},
        ),
        (
            bSSFPSimulator(flip=60.0, TR=10.0, TE=5.0),
            {"T1": 1000.0, "T2": 100.0},
        ),
        (_mp2rage(), {"T1": 1000.0}),
    ],
    ids=["SPGR", "bSSFP", "MP2RAGE"],
)
def test_execution_setting_is_not_a_closed_form_protocol_argument(
    sequence, tissue, execution
) -> None:
    expected = sequence.simulate(**tissue)
    torch.testing.assert_close(
        sequence.simulate(**tissue, execution=execution), expected
    )
    torch.testing.assert_close(
        sequence.bind(execution=execution).simulate(**tissue), expected
    )
    signal, derivative = simulate(sequence, diff="T1", **tissue, execution=execution)
    expected_signal, expected_derivative = sequence.jacobian("T1", **tissue)
    torch.testing.assert_close(signal, expected_signal)
    torch.testing.assert_close(derivative, expected_derivative)
