"""Compressed ADC evolution agrees with transverse Bloch free evolution."""

import numpy as np
import pytest
import torch

from blochsim.sequence import ReadoutModulation


@pytest.mark.parametrize("from_excitation", [False, True])
def test_compressed_readout_matches_analytic_modulation(from_excitation):
    # Include times before and after the echo and both signs of off-resonance.
    tau = np.linspace(-0.002, 0.003, 41)
    since = np.r_[tau[:20], tau[20:] + 0.012]
    phase = since if from_excitation else tau
    t2 = torch.tensor([0.04, 0.08, 0.08, 0.04])
    t2_prime = torch.tensor([0.025, float("inf"), float("inf"), 0.025])
    frequency = torch.tensor([-123.4, -10.2, 44.1, 200.6])
    modulation = ReadoutModulation(tau, since, phase, t2, t2_prime, frequency)
    actual = modulation.coefficients(torch.arange(4)) @ modulation.basis.mT
    expected = torch.exp(
        -torch.as_tensor(tau)[None] / t2[:, None]
        - torch.as_tensor(np.abs(since))[None] / t2_prime[:, None]
        - 2j * torch.pi * frequency[:, None] * torch.as_tensor(phase)[None]
    ).to(actual.dtype)
    # The tolerance is a relative Frobenius residual, not a per-sample bound.
    assert torch.linalg.norm(actual - expected) / torch.linalg.norm(expected) < 0.01
    torch.testing.assert_close(
        modulation.basis.mH @ modulation.basis,
        torch.eye(modulation.rank, dtype=modulation.basis.dtype),
        atol=1e-5,
        rtol=1e-5,
    )


def test_readout_selection_and_empty_tissue():
    tau = np.linspace(0, 0.001, 3)
    empty = torch.empty(0)
    modulation = ReadoutModulation(tau, tau, tau, empty, empty, empty)
    assert modulation.coefficients(torch.empty(0, dtype=torch.long)).shape == (
        0,
        modulation.rank,
    )
    with pytest.raises(ValueError, match="time arrays"):
        ReadoutModulation([], [], [], empty, empty, empty)


def test_streamed_basis_spans_readout_with_more_than_initial_sketch_rows():
    tau = np.linspace(-0.006, 0.006, 129)
    since = tau + 0.01
    t2 = torch.full((96,), 0.06)
    t2_prime = torch.full_like(t2, 0.05)
    frequency = torch.linspace(-150, 150, t2.numel())
    modulation = ReadoutModulation(tau, since, tau, t2, t2_prime, frequency)
    actual = modulation.coefficients(torch.arange(t2.numel())) @ modulation.basis.mT
    expected = torch.exp(
        -torch.as_tensor(tau)[None] / t2[:, None]
        - torch.as_tensor(np.abs(since))[None] / t2_prime[:, None]
        - 2j * torch.pi * frequency[:, None] * torch.as_tensor(tau)[None]
    ).to(actual.dtype)
    assert torch.linalg.norm(actual - expected) / torch.linalg.norm(expected) < 0.01
    assert modulation.rank < 64


def test_rank_deficient_square_sketch_has_one_finite_direction():
    from blochsim.sequence._readout import _span

    column = torch.ones((10, 1), dtype=torch.complex64)
    basis = _span(lambda: iter([column]), 10, 1e-3, torch.device("cpu"))
    assert basis.shape == (10, 1)
    assert torch.isfinite(basis).all()
    torch.testing.assert_close(
        basis @ (basis.mH @ column), column, rtol=1e-5, atol=1e-5
    )
