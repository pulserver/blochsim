"""MPnRAGE tests."""

from blochsim import simulate
from blochsim.simulators import MPnRAGESimulator


def test_scalar_forward():
    sig = simulate(MPnRAGESimulator(), nshots=100, flip=5.0, TR=10.0, T1=1000.0)
    assert sig.shape == (100,)


def test_multiple_forward():
    sig = simulate(
        MPnRAGESimulator(), nshots=100, flip=5.0, TR=10.0, T1=(200, 500, 1000.0)
    )
    assert sig.shape == (3, 100)


def test_scalar_derivative():
    _, dsig = simulate(
        MPnRAGESimulator(), nshots=100, flip=5.0, TR=10.0, T1=1000.0, diff="T1"
    )
    assert dsig.shape == (100,)


def test_multiple_derivative():
    _, dsig = simulate(
        MPnRAGESimulator(),
        nshots=100,
        flip=5.0,
        TR=10.0,
        T1=(200, 500, 1000.0),
        diff="T1",
    )
    assert dsig.shape == (3, 100)
