"""Named simulation functions use the model's evaluation."""

import numpy as np
import pytest
import torch

import blochsim
from blochsim import SignalModel, models, simulators


@pytest.mark.parametrize("array", [np.asarray, torch.as_tensor])
@pytest.mark.parametrize(
    "model, function, protocol, tissue, diff",
    [
        (
            models.SPGRModel,
            simulators.spgr_sim,
            dict(flip=[10.0, 20.0], TR=15.0, TE=5.0),
            dict(T1=[800.0, 1200.0], T2star=30.0),
            "T1",
        ),
        (
            models.FSEModel,
            simulators.fse_sim,
            dict(flip=[150.0] * 4, ESP=5.0, TR=3000.0),
            dict(T1=1000.0, T2=[60.0, 80.0]),
            ("T1", "T2"),
        ),
        (
            models.SPGRTrainModel,
            simulators.spgr_train_sim,
            dict(flip=10.0, TR=8.0, TE=4.0, nshots=4),
            dict(T1=1000.0, T2=[60.0, 80.0]),
            "T2",
        ),
        (
            models.bSSFPTrainModel,
            simulators.bssfp_train_sim,
            dict(flip=40.0, TR=8.0, TE=4.0, nshots=4),
            dict(T1=1000.0, T2=[60.0, 80.0]),
            "T2",
        ),
    ],
)
def test_entry_points_have_the_same_signal_and_jacobian(
    array, model, function, protocol, tissue, diff
):
    tissue = {
        name: array(value) if isinstance(value, list) else value
        for name, value in tissue.items()
    }
    acquisition = model(**protocol)
    expected = acquisition._jacobian(diff=diff, **tissue)
    for result in (function(diff=diff, **protocol, **tissue),):
        for actual, reference in zip(result, expected, strict=True):
            assert type(actual) is type(reference)
            assert actual.shape == reference.shape
            assert actual.dtype == reference.dtype
            torch.testing.assert_close(
                torch.as_tensor(actual), torch.as_tensor(reference)
            )
    torch.testing.assert_close(
        torch.as_tensor(function(**protocol, **tissue)),
        torch.as_tensor(acquisition(**tissue)),
    )


def test_model_catalogue_is_not_a_simulator_hierarchy():
    assert len(models.__all__) == 26
    assert all(
        issubclass(getattr(models, name), SignalModel) for name in models.__all__
    )
    assert not hasattr(blochsim, "Simulator")
    assert not hasattr(blochsim, "simulate")
    assert not hasattr(models.FSEModel(), "simulate")
    assert len(simulators.__all__) == 26


def test_mpnrage_model_matches_mprage_train():
    values = dict(flip=5.0, TR=10.0, nshots=8, T1=1000.0)
    torch.testing.assert_close(
        simulators.mpnrage_sim(**values),
        models.MPRAGEModel(reference=0, sampled="all", TI=0.0)(**values),
    )


def test_every_one_shot_function_has_exactly_one_concrete_model(monkeypatch):
    monkeypatch.setattr(simulators, "_simulate", lambda model, diff, values: model)
    wrapped = [getattr(simulators, name)() for name in simulators.__all__]
    assert len(set(wrapped)) == len(wrapped)
    assert set(wrapped) == {getattr(models, name) for name in models.__all__}
