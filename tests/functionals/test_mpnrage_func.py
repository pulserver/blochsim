"""MPnRAGE tests: MPRAGE with every shot sampled from the first."""

from blochsim import simulate
from blochsim.simulators import MPRAGESimulator

MPnRAGE = MPRAGESimulator(TI=0.0, reference=0, sampled="all")


def test_scalar_forward():
    sig = simulate(MPnRAGE, nshots=100, flip=5.0, TR=10.0, T1=1000.0)
    assert sig.shape == (100,)


def test_multiple_forward():
    sig = simulate(MPnRAGE, nshots=100, flip=5.0, TR=10.0, T1=(200, 500, 1000.0))
    assert sig.shape == (3, 100)


def test_scalar_derivative():
    _, dsig = simulate(MPnRAGE, nshots=100, flip=5.0, TR=10.0, T1=1000.0, diff="T1")
    assert dsig.shape == (100,)


def test_multiple_derivative():
    _, dsig = simulate(
        MPnRAGE,
        nshots=100,
        flip=5.0,
        TR=10.0,
        T1=(200, 500, 1000.0),
        diff="T1",
    )
    assert dsig.shape == (3, 100)
