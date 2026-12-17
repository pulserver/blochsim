"""What every shipped simulator promises about the names and samples a call takes."""

from __future__ import annotations

import pytest
import torch

from blochsim import Simulator
from blochsim.simulators import (
    InversionRecoverySimulator,
    MP2RAGESimulator,
    MPRAGESimulator,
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
        TRspgr=7.0,
        TRmp2rage=5000.0,
        nshots=(40, 60),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_mprage_recording_all_returns_every_shot_of_the_train(device) -> None:
    sequence = MPRAGESimulator(TI=500.0, flip=5.0, TRspgr=5.0, nshots=(3, 4))
    T1 = torch.tensor([800.0, 1400.0], device=device)
    train = sequence.simulate(T1=T1, record="all")
    centre = sequence.simulate(T1=T1)

    assert train.shape == (2, 8)
    torch.testing.assert_close(train[..., 3], centre)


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


def test_mp2rage_recording_all_plays_both_blocks() -> None:
    sequence = _mp2rage()
    assert sequence.simulate(T1=1000.0, record="all").shape == (2 * 100,)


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
            MPRAGESimulator(TI=500.0, flip=5.0, TRspgr=5.0, nshots=8),
            ("TI", "flip", "TRspgr", "nshots", "phases"),
        ),
    ],
    ids=["closed form", "EPG"],
)
def test_variables_name_the_protocol_whichever_way_the_model_is_written(
    sequence, protocol
) -> None:
    assert sequence.variables == protocol
