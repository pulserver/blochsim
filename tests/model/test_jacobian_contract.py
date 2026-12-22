"""The Jacobian shape contract must not drift.

One directional derivative per differentiated property covers every voxel, so
what a caller sees is a parameter axis that a single name collapses and a
sequence of names keeps.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import blochsim
from blochsim import ClosedFormModel

FLIP = np.ones(7) * 120.0
ECHOES = 7


def _fse(t1, t2, diff):
    return blochsim.models.FSEModel()._jacobian(
        diff=diff, flip=FLIP, ESP=5.0, T1=t1, T2=t2, B1=1.0
    )


VECTOR_T1 = torch.tensor([800.0, 1000.0, 1200.0])
VECTOR_T2 = torch.tensor([50.0, 70.0, 90.0])


@pytest.mark.parametrize(
    ("t1", "t2", "diff", "signal_shape", "jacobian_shape"),
    [
        (1000.0, 80.0, "T2", (ECHOES,), (ECHOES,)),
        (VECTOR_T1, VECTOR_T2, "T2", (3, ECHOES), (3, ECHOES)),
        (1000.0, 80.0, ("T1", "T2"), (ECHOES,), (2, ECHOES)),
        (VECTOR_T1, VECTOR_T2, ("T1", "T2"), (3, ECHOES), (3, 2, ECHOES)),
        (VECTOR_T1, VECTOR_T2, ("T1", "T2", "B1"), (3, ECHOES), (3, 3, ECHOES)),
    ],
)
def test_jacobian_shapes(t1, t2, diff, signal_shape, jacobian_shape) -> None:
    """A bare string ``diff`` collapses the parameter axis; a tuple keeps it."""
    signal, jacobian = _fse(t1, t2, diff)
    assert signal.shape == signal_shape
    assert jacobian.shape == jacobian_shape


def test_jacobian_matches_finite_differences() -> None:
    """Forward mode is exact where central differences are only close."""
    step = 1e-2
    _, jacobian = _fse(VECTOR_T1, VECTOR_T2, "T2")
    forward = blochsim.models.FSEModel()(
        flip=FLIP, ESP=5.0, T1=VECTOR_T1, T2=VECTOR_T2 + step
    )
    backward = blochsim.models.FSEModel()(
        flip=FLIP, ESP=5.0, T1=VECTOR_T1, T2=VECTOR_T2 - step
    )
    numerical = (forward - backward) / (2.0 * step)
    assert torch.allclose(jacobian, numerical, atol=1e-4)


def test_signal_matches_undifferentiated_call() -> None:
    """The primal returned alongside the Jacobian is the ordinary signal."""
    signal, _ = _fse(VECTOR_T1, VECTOR_T2, "T2")
    plain = blochsim.models.FSEModel()(flip=FLIP, ESP=5.0, T1=VECTOR_T1, T2=VECTOR_T2)
    assert torch.equal(signal, plain)


def test_the_answer_comes_back_in_the_array_library_it_was_asked_in() -> None:
    """NumPy in, NumPy out -- and the same numbers either way.

    The tissue decides, since the signal is per voxel. A caller who works in
    NumPy never sees a torch tensor, and never converts one.
    """
    numpy_t1 = VECTOR_T1.numpy()
    numpy_t2 = VECTOR_T2.numpy()
    signal, jacobian = blochsim.models.FSEModel()._jacobian(
        diff="T2", flip=FLIP, ESP=5.0, T1=numpy_t1, T2=numpy_t2
    )
    assert isinstance(signal, np.ndarray)
    assert isinstance(jacobian, np.ndarray)

    same, _ = _fse(VECTOR_T1, VECTOR_T2, "T2")
    assert np.array_equal(signal, same.numpy())


class _DecayModel(ClosedFormModel):
    """The smallest model there is: one property, one closed form."""

    properties = {"decay": None}

    def evaluate(self, properties, *, times):
        return torch.exp(-times / properties["decay"][..., None])


def test_a_model_of_ones_own_gets_the_same_contract() -> None:
    """Nothing in the contract is particular to the shipped models."""
    model = _DecayModel()
    signal, jacobian = model._jacobian(
        diff="decay",
        decay=torch.tensor([50.0, 100.0, 200.0]),
        times=torch.linspace(0.0, 100.0, ECHOES),
    )

    assert signal.shape == (3, ECHOES)
    assert jacobian.shape == (3, ECHOES)
    times = torch.linspace(0.0, 100.0, ECHOES)
    decay = torch.tensor([50.0, 100.0, 200.0])[:, None]
    expected = times / decay.square() * torch.exp(-times / decay)
    assert torch.allclose(jacobian, expected, atol=1e-4)


@pytest.mark.parametrize("t1", [1000.0, torch.tensor([800.0, 1000.0, 1200.0])])
def test_spgr_scalar_signal_parameter_axis(t1):
    model = blochsim.models.SPGRModel(flip=13.0, TR=10.0, TE=5.0)
    values = dict(T1=t1, T2star=30.0)
    signal, jac = model._jacobian(diff=("T1", "T2star"), **values)
    assert jac.shape == (*signal.shape, 2)
    torch.testing.assert_close(signal, model(**values))
    for i, name in enumerate(("T1", "T2star")):
        _, column = model._jacobian(diff=name, **values)
        torch.testing.assert_close(column, jac[..., i])


@pytest.mark.parametrize("amplitude", [False, True])
def test_spgr_scalar_reconstruction_operator(amplitude):
    model = blochsim.models.SPGRModel(flip=13.0, TR=10.0, TE=5.0)
    operator = blochsim.ModelOperator(model, "T1", "T2star", amplitude=amplitude)
    x = operator.initial((3,), T1=1000.0, T2star=30.0)
    signal = operator.A(x)
    jac = operator.jacobian(x)
    assert signal.shape == (3, 1)
    assert jac.shape == (3, operator.channels, 1)
    d = torch.ones_like(x)
    torch.testing.assert_close(operator.A_jvp(x, d), (jac * d[..., None]).sum(-2))
    torch.testing.assert_close(
        operator.A_vjp(x, signal), (jac.conj() * signal[..., None, :]).sum(-1).real
    )


@pytest.mark.parametrize("exc_phase", [90.0, 180.0])
def test_automatic_repetition_jacobian_matches_signal_difference(exc_phase):
    model = blochsim.models.FSEModel(
        flip=[140.0, 120.0, 110.0],
        ESP=8.0,
        TR=450.0,
        exc_flip=65.0,
        exc_phase=exc_phase,
        repetitions="auto",
    )
    t1 = torch.tensor([800.0, 1500.0])
    t2 = torch.tensor([45.0, 90.0])
    j = model.jacobian("T1", "T2", T1=t1, T2=t2)
    for i, (name, value, step) in enumerate((("T1", t1, 1.0), ("T2", t2, 0.05))):
        values = {"T1": t1, "T2": t2}
        plus = model(**{**values, name: value + step})
        minus = model(**{**values, name: value - step})
        numerical = (plus - minus) / (2 * step)
        torch.testing.assert_close(j[:, i], numerical, rtol=0.01, atol=1e-5)
