"""The host kernel behind ``compose_spinor``, against matrix exponentials.

A call that carries no derivatives and holds everything on the host is
composed by ``_spinor_cpu``. Each test pins that path against the pulse
exponentiated sample by sample as 2x2 matrices, which shares none of the
kernel's algebra, or against the differentiable composition it stands in for.
"""

import pytest
import torch

from blochsim.sequence._transition import compose_spinor


def _exponentiated(drive: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
    """``(spins, 2, 2)`` products of ``expm(-i/2 (x sx + y sy + z sz))`` in play order.

    ``drive`` is ``(samples, spins)`` complex and ``turns`` ``(samples,
    spins)`` real, in radians per sample.
    """
    pauli = torch.tensor(
        [[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
        dtype=torch.complex128,
    )
    spins = drive.shape[1]
    net = torch.eye(2, dtype=torch.complex128).repeat(spins, 1, 1)
    for sample in range(drive.shape[0]):
        field = (
            drive[sample].real[:, None, None] * pauli[0]
            + drive[sample].imag[:, None, None] * pauli[1]
            + turns[sample][:, None, None] * pauli[2]
        )
        net = torch.matrix_exp(-0.5j * field) @ net
    return net


def _pulse(samples: int, spins: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    drive = 0.05 * torch.complex(
        torch.randn(samples, generator=generator, dtype=torch.float64),
        torch.randn(samples, generator=generator, dtype=torch.float64),
    )
    turns = 0.02 * torch.randn(samples, spins, generator=generator, dtype=torch.float64)
    return drive, turns


def test_a_pulse_under_a_held_detuning_is_the_product_of_its_exponentials():
    drive, turns = _pulse(200, 37, seed=1)
    held = turns[0]

    a, b = compose_spinor(drive, held)

    expected = _exponentiated(drive[:, None].expand(-1, 37), held.expand(200, -1))
    assert torch.allclose(a, expected[:, 0, 0], atol=1e-12)
    assert torch.allclose(b, expected[:, 0, 1], atol=1e-12)


def test_a_pulse_under_a_moving_gradient_is_the_product_of_its_exponentials():
    drive, turns = _pulse(200, 130, seed=2)

    a, b = compose_spinor(drive, list(turns))

    expected = _exponentiated(drive[:, None].expand(-1, 130), turns)
    assert torch.allclose(a, expected[:, 0, 0], atol=1e-12)
    assert torch.allclose(b, expected[:, 0, 1], atol=1e-12)


def test_a_drive_of_its_own_per_spin_is_the_product_of_its_exponentials():
    generator = torch.Generator().manual_seed(3)
    drive = 0.05 * torch.randn(90, 2, 3, generator=generator, dtype=torch.complex128)
    held = 0.01 * torch.randn(2, 3, generator=generator, dtype=torch.float64)

    a, b = compose_spinor(drive, held)

    expected = _exponentiated(drive.reshape(90, 6), held.reshape(1, 6).expand(90, -1))
    assert a.shape == held.shape
    assert torch.allclose(a.reshape(-1), expected[:, 0, 0], atol=1e-12)
    assert torch.allclose(b.reshape(-1), expected[:, 0, 1], atol=1e-12)


def test_the_host_kernel_gives_the_pair_the_differentiable_composition_does():
    drive, turns = _pulse(300, 70, seed=4)
    tracked = [turn.clone().requires_grad_() for turn in turns]

    fast = compose_spinor(drive, list(turns))
    slow = compose_spinor(drive, tracked)

    assert slow[0].requires_grad
    for native, composed in zip(fast, slow, strict=True):
        assert torch.allclose(native, composed.detach(), atol=1e-13)


def test_a_moving_gradient_shorter_than_the_drive_is_refused():
    drive, turns = _pulse(20, 4, seed=5)

    with pytest.raises(ValueError, match="samples"):
        compose_spinor(drive, list(turns[:-1]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_a_pulse_on_the_card_gives_the_pair_the_host_kernel_does():
    drive, turns = _pulse(200, 50, seed=6)

    host = compose_spinor(drive, list(turns))
    card = compose_spinor(drive.cuda(), [turn.cuda() for turn in turns])

    for on_host, on_card in zip(host, card, strict=True):
        assert torch.allclose(on_host, on_card.cpu(), atol=1e-12)


def _tracked_slope(drive, tangent, turns):
    """The pair's derivative along ``tangent``, by autograd through the composition."""
    from blochsim._derivative import directional_derivatives

    values, (slopes,) = directional_derivatives(
        lambda step: compose_spinor(drive + tangent * step, turns),
        (torch.zeros((), dtype=torch.float64),),
        ((torch.ones((), dtype=torch.float64),),),
    )
    return values, slopes


@pytest.mark.parametrize("moving", [False, True], ids=["held", "moving"])
def test_the_host_tangent_is_the_derivative_autograd_takes(moving):
    from blochsim.sequence._transition import _composed_with_slope

    generator = torch.Generator().manual_seed(5)
    samples = 400
    # Flips from none at all, where the step's coefficients are series, to
    # several turns, per spin.
    flip = torch.linspace(0.0, 12.0, 24, dtype=torch.float64)
    shape = torch.randn(samples, generator=generator, dtype=torch.complex128) / samples
    drive = shape[:, None] * flip
    tangent = shape[:, None].expand(-1, flip.numel())
    turns = 0.01 * torch.randn(samples, 24, generator=generator, dtype=torch.float64)
    turns[:, 0] = 0.0
    held = turns[0]
    turn_z = list(turns) if moving else held

    a, b, slope_a, slope_b = _composed_with_slope(drive, tangent, turn_z)
    (ref_a, ref_b), (ref_slope_a, ref_slope_b) = _tracked_slope(drive, tangent, turn_z)

    assert torch.allclose(a, ref_a.detach(), atol=1e-12)
    assert torch.allclose(b, ref_b.detach(), atol=1e-12)
    assert torch.allclose(slope_a, ref_slope_a, atol=1e-10)
    assert torch.allclose(slope_b, ref_slope_b, atol=1e-10)


def test_a_table_slope_is_the_derivative_of_its_values():
    import numpy as np

    from blochsim.sequence._description import rf_definition
    from blochsim.sequence._transition import transition_table

    grid = np.linspace(-2.0, 2.0, 256)
    sinc = rf_definition(np.sinc(grid), dwell_s=1e-5, bandwidth_hz=2e3)
    positions = torch.linspace(-1.0, 1.0, 9, dtype=torch.float64)
    table = transition_table(
        sinc, positions, bins=400, theta_max=4.0 * torch.pi, carrier_hz=500.0
    )

    step = 4.0 * torch.pi / 399
    for values, slopes in ((table.a, table.slope_a), (table.b, table.slope_b)):
        differenced = (values[:, 2:] - values[:, :-2]) / (2.0 * step)
        assert torch.allclose(differenced, slopes[:, 1:-1], atol=2e-4)
