"""MRF tests."""

import numpy as np
from pytest import fixture

from blochsim import simulate
from blochsim.models import MRFModel


@fixture
def flip():
    return np.linspace(5.0, 60.0, 100, dtype=np.float32)


def test_scalar_forward(flip):
    sig = simulate(MRFModel(), flip=flip, TR=10.0, T1=1000.0, T2=100.0)
    assert sig.shape == (100,)


def test_multiple_forward(flip):
    sig = simulate(MRFModel(), flip=flip, TR=10.0, T1=(200, 500, 1000.0), T2=100.0)
    assert sig.shape == (3, 100)


def test_scalar_derivative(flip):
    _, dsig = simulate(MRFModel(), flip=flip, TR=10.0, T1=1000.0, T2=100.0, diff="T1")
    assert dsig.shape == (100,)


def test_multiple_derivative(flip):
    _, dsig = simulate(
        MRFModel(), flip=flip, TR=10.0, T1=(200, 500, 1000.0), T2=100.0, diff="T1"
    )
    assert dsig.shape == (3, 100)


def test_scalar_gradient(flip):
    _, grad = simulate(
        MRFModel(), flip=flip, TR=10.0, T1=1000.0, T2=100.0, diff=("T1", "T2")
    )
    assert grad.shape == (2, 100)


def test_multiple_gradient(flip):
    _, grad = simulate(
        MRFModel(),
        flip=flip,
        TR=10.0,
        T1=(200, 500, 1000.0),
        T2=100.0,
        diff=("T1", "T2"),
    )
    assert grad.shape == (3, 2, 100)


def test_current_simulator_protocol_arguments_pass_through(flip):
    """The convenience call accepts protocol fields added to MRFModel."""
    from blochsim.models import MRFModel

    phases = np.linspace(0.0, 117.0, flip.size, dtype=np.float32)
    got = simulate(
        MRFModel(), flip=flip, TR=10.0, T1=1000.0, T2=100.0, phases=phases, B0=23.0
    )
    expected = MRFModel(flip=flip, TR=10.0, phases=phases)(T1=1000.0, T2=100.0, B0=23.0)
    np.testing.assert_allclose(got, expected)
