"""FSE tests."""

import numpy as np
from pytest import fixture

from blochsim import simulate
from blochsim.models import FSEModel


@fixture
def flip():
    return np.linspace(5.0, 60.0, 100, dtype=np.float32)


def test_scalar_forward(flip):
    sig = simulate(FSEModel(), flip=flip, ESP=1.0, T1=1000.0, T2=100.0)
    assert sig.shape == (100,)


def test_multiple_forward(flip):
    sig = simulate(FSEModel(), flip=flip, ESP=1.0, T1=(200, 500, 1000.0), T2=100.0)
    assert sig.shape == (3, 100)


def test_scalar_derivative(flip):
    _, dsig = simulate(FSEModel(), flip=flip, ESP=1.0, T1=1000.0, T2=100.0, diff="T1")
    assert dsig.shape == (100,)


def test_multiple_derivative(flip):
    _, dsig = simulate(
        FSEModel(), flip=flip, ESP=1.0, T1=(200, 500, 1000.0), T2=100.0, diff="T1"
    )
    assert dsig.shape == (3, 100)


def test_scalar_gradient(flip):
    _, grad = simulate(
        FSEModel(), flip=flip, ESP=1.0, T1=1000.0, T2=100.0, diff=("T1", "T2")
    )
    assert grad.shape == (2, 100)


def test_multiple_gradient(flip):
    _, grad = simulate(
        FSEModel(),
        flip=flip,
        ESP=1.0,
        T1=(200, 500, 1000.0),
        T2=100.0,
        diff=("T1", "T2"),
    )
    assert grad.shape == (3, 2, 100)


def test_current_simulator_physics_passes_through(flip):
    """The convenience call does not hide physics the SignalModel accepts."""
    from blochsim.models import FSEModel

    got = simulate(FSEModel(), flip=flip, ESP=5.0, T1=1000.0, T2=100.0, B0=17.0)
    expected = FSEModel(
        flip=flip,
        ESP=5.0,
    )(T1=1000.0, T2=100.0, B0=17.0)
    np.testing.assert_allclose(got, expected)
