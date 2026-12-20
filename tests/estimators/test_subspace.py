"""What a temporal basis keeps, and whether it says so honestly.

The reason to compress is speed, and the reason it is safe is that the error
is known before it is paid. So the test that matters is not that the basis
exists but that ``retained`` is the approximation itself.
"""

from __future__ import annotations

import pytest
import torch

from blochsim import (
    Subspace,
)
from blochsim.models import FSEModel

RANKS = (1, 2, 4, 8)


def _dictionary(count: int = 240, echoes: int = 64) -> torch.Tensor:
    """An FSE dictionary, which is what a real subspace is fitted to."""
    generator = torch.Generator().manual_seed(0)
    t1 = 200.0 + 2800.0 * torch.rand(count, generator=generator)
    t2 = 20.0 + 250.0 * torch.rand(count, generator=generator)
    simulator = FSEModel(ESP=5.0, TR=3000.0, states=10)
    return simulator(flip=torch.full((echoes,), 150.0), T1=t1, T2=t2)


@pytest.mark.parametrize("rank", RANKS)
def test_retained_is_the_error_it_will_cost(rank: int) -> None:
    """One minus the retained energy is the relative squared error, exactly.

    Not approximately and not a bound: the fraction the basis reports is the
    same number as projecting the dictionary through it and measuring.
    """
    dictionary = _dictionary()
    subspace = Subspace(dictionary, rank)

    through = subspace.expand(subspace.project(dictionary))
    measured = (
        dictionary - through
    ).abs().square().sum() / dictionary.abs().square().sum()

    assert subspace.retained_energy == pytest.approx(1.0 - float(measured), abs=1e-6)


def test_a_full_rank_basis_loses_nothing() -> None:
    """At the rank the signals actually span, the round trip is the identity."""
    dictionary = _dictionary(count=32, echoes=16)
    subspace = Subspace(dictionary, 16)

    through = subspace.expand(subspace.project(dictionary))

    assert subspace.retained_energy == pytest.approx(1.0, abs=1e-6)
    assert torch.allclose(through, dictionary, atol=1e-5)


def test_the_basis_is_orthonormal() -> None:
    """Projection is a rotation onto the kept directions, so norms mean what
    they mean in the full space."""
    subspace = Subspace(_dictionary(), 6)

    gram = subspace.basis.mH @ subspace.basis

    assert torch.allclose(gram, torch.eye(6, dtype=gram.dtype), atol=1e-5)


def test_an_echo_train_needs_very_few_directions() -> None:
    """A relaxation-driven train is why any of this is worth doing."""
    subspace = Subspace(_dictionary(), 8)

    assert subspace.retained_energy > 0.9999
    assert subspace.rank == 8
    assert subspace.contrasts == 64


@pytest.mark.parametrize("rank", [0, -1])
def test_a_rank_must_be_positive(rank: int) -> None:
    with pytest.raises(ValueError, match="rank must be positive"):
        Subspace(_dictionary(), rank)


def test_a_rank_beyond_the_signals_is_refused() -> None:
    """Asking for more directions than the signals span is a mistake, not a
    silently padded basis."""
    with pytest.raises(ValueError, match="exceeds"):
        Subspace(_dictionary(count=4, echoes=8), 6)


def test_the_leading_axes_are_flattened() -> None:
    """A dictionary and a training set are the same input to a fit."""
    dictionary = _dictionary(count=60, echoes=32)

    flat = Subspace(dictionary, 5)
    shaped = Subspace(dictionary.reshape(6, 10, 32), 5)

    assert torch.allclose(flat.basis, shaped.basis, atol=1e-6)


def test_complex_signals_of_the_span_round_trip() -> None:
    """``expand`` undoes ``project`` on the span for complex signals too.

    A real dictionary cannot tell ``s @ B`` from ``s @ conj(B)``; a complex one,
    whose atoms do not share one phase, can.
    """
    generator = torch.Generator().manual_seed(0)
    basis = torch.linalg.qr(
        torch.randn(50, 3, dtype=torch.complex64, generator=generator)
    )[0]
    signals = torch.randn(10, 3, dtype=torch.complex64, generator=generator) @ basis.mT
    subspace = Subspace(signals, 3)

    coefficients = subspace.project(signals)

    torch.testing.assert_close(
        subspace.expand(coefficients), signals, rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        coefficients, signals @ subspace.basis.conj(), rtol=1e-6, atol=1e-6
    )
    # mri-nufft's MRISubspace expands with conj(modes) and projects with modes.
    torch.testing.assert_close(
        coefficients @ subspace.basis.mH.resolve_conj().conj(),
        signals,
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(
        signals @ subspace.basis.mH.resolve_conj().mT,
        coefficients,
        rtol=1e-5,
        atol=1e-5,
    )


def test_tolerance_fit_preserves_a_rare_signal_direction() -> None:
    generator = torch.Generator().manual_seed(0)
    common, rare = torch.linalg.qr(
        torch.randn(1344, 2, dtype=torch.complex64, generator=generator)
    ).Q.T
    rows = 16384
    values = torch.cat([common.expand(rows, -1), rare[None] * (0.003 * rows) ** 0.5])
    subspace = Subspace(values, tolerance=1e-2, max_rank=32)
    assert subspace.rank == 2
    measured = (
        values - subspace.expand(subspace.project(values))
    ).norm() / values.norm()
    assert measured < 1e-2


def test_tolerance_fit_reports_when_rank_cap_is_insufficient() -> None:
    values = torch.eye(32, dtype=torch.complex64)
    fit = Subspace(values, tolerance=0.01, max_rank=3)
    assert fit.rank == 3
    assert fit.retained_energy == pytest.approx(3 / 32, abs=1e-6)


def test_tolerance_fit_exact_case() -> None:
    values = torch.diag(torch.tensor([10.0, 1.0, 0.01]))
    fit = Subspace(values, tolerance=0.02)
    assert fit.rank == 2
    residual = (
        (values - fit.expand(fit.project(values))).norm() / values.norm()
    ).item()
    assert residual < 0.02
    assert fit.retained_energy == pytest.approx(1.0 - residual**2, abs=1e-6)


def test_imported_basis_preserves_available_spectrum():
    basis = torch.eye(3)[:, :2]
    imported = Subspace(basis=basis, singular_values=[4.0, 3.0, 1.0])

    torch.testing.assert_close(imported.basis, basis)
    torch.testing.assert_close(imported.singular_values, torch.tensor([4.0, 3.0, 1.0]))
    assert imported.retained_energy == pytest.approx(25 / 26)
    assert Subspace(basis=basis).retained_energy is None


@pytest.mark.parametrize("basis", [torch.ones(3), torch.ones(2, 3)])
def test_imported_basis_requires_contrasts_by_rank_shape(basis):
    with pytest.raises(ValueError, match="basis must have shape"):
        Subspace(basis=basis)


@pytest.mark.parametrize("spectrum", [torch.ones(1), torch.ones(2, 2)])
def test_imported_spectrum_requires_all_retained_directions(spectrum):
    with pytest.raises(ValueError, match="singular values must include"):
        Subspace(basis=torch.eye(3)[:, :2], singular_values=spectrum)
