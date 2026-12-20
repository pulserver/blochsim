"""Compressed free evolution of transverse magnetization during ADC readouts."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator

import numpy as np
import torch

from blochsim._subspace import _energy

# Frequency grid spacing is limited by the phase accrued across the readout.
_TABLE_STEP, _SVD_STEP = 0.5, 4.0
_TABLED_TURN, _FITTED_TURN = 0.015, 0.25
_READOUT_TERMS = 512
_BUDGET = 1 << 28


def _range(
    blocks: Callable[[], Iterator[torch.Tensor]], guess: torch.Tensor
) -> torch.Tensor:
    """Return an orthonormal basis of ``guess`` after one power iteration of the columns ``blocks`` yields."""
    found = torch.linalg.qr(guess).Q
    powered = torch.zeros_like(guess)
    for block in blocks():
        powered += block @ (block.mH @ found)
    return torch.linalg.qr(powered).Q


def _span(
    blocks: Callable[[], Iterator[torch.Tensor]],
    rows: int,
    tolerance: float,
    device: torch.device,
) -> torch.Tensor:
    """Return an orthonormal basis of the fewest leading directions spanning the columns ``blocks`` yields, to a relative residual, ``(rows, terms)``.

    A randomized range finder with one power iteration, over column blocks
    generated as it goes, its sketch doubled until the residual is met or it
    reaches :data:`_READOUT_TERMS`.
    """
    sketch = min(64, rows, _READOUT_TERMS)
    generator = torch.Generator(device=device).manual_seed(0)
    while True:
        guess = torch.zeros((rows, sketch), dtype=torch.complex64, device=device)
        total = 0.0
        for block in blocks():
            total += float(_energy(block))
            if sketch < rows:
                guess += block @ torch.randn(
                    (block.shape[1], sketch),
                    dtype=torch.complex64,
                    device=device,
                    generator=generator,
                )
        if sketch >= rows:
            # The sketch spans every row; a QR of a rank-deficient square
            # complex64 sketch returns NaN.
            found = torch.eye(rows, dtype=torch.complex64, device=device)
        else:
            found = _range(blocks, guess)
        gram = torch.zeros((sketch, sketch), dtype=torch.complex64, device=device)
        for block in blocks():
            projected = found.mH @ block
            gram += projected @ projected.mH
        energy, directions = torch.linalg.eigh(gram)
        energy, directions = energy.flip(0).double(), directions.flip(1)
        residual = 1.0 - torch.cumsum(energy, 0) / max(total, 1e-300)
        rank = int(torch.count_nonzero(residual > tolerance**2)) + 1
        if rank < sketch or sketch >= min(rows, _READOUT_TERMS):
            rank = max(1, min(rank, sketch, rows))
            return found @ directions[:, :rank]
        sketch = min(2 * sketch, rows, _READOUT_TERMS)


class ReadoutModulation:
    """Low-rank transverse evolution during a set of ADC sampling intervals.

    Model transverse relaxation relative to an echo, reversible dephasing
    relative to a refocused coherence, and bulk off-resonance. The basis is
    fitted in bounded-memory blocks and the coefficients tabulated in
    frequency, so a large set of spatial entries need not hold a dense
    entry-by-sample signal matrix.

    The modulation is
    ``exp(-echo_offset_s / t2_s - abs(unrefocused_s) / t2_prime_s)
    * exp(-2j*pi*frequency_hz*precession_s)``. The caller supplies the
    signed time appropriate to the coherence pathway; this model does not
    infer it from gradients or account for spatial encoding.

    Parameters
    ----------
    echo_offset_s : array-like
        Signed time from the echo (s), one per sample. Negative values
        restore decay already included in the echo's magnetization.
    unrefocused_s : array-like
        Unrefocused dephasing time (s), one per sample.
    precession_s : array-like
        Signed off-resonance phase evolution time (s), one per sample.
    t2_s : torch.Tensor
        Transverse relaxation time (s), one per spatial entry.
    t2_prime_s : torch.Tensor
        Reversible dephasing time (s), one per entry; infinity disables it.
    frequency_hz : torch.Tensor
        Off-resonance frequency (Hz), one per entry.
    tolerance : float, default=0.01
        Target relative residual for the temporal basis; its rank is capped
        at 512, so this is not a guaranteed bound in all cases.

    Attributes
    ----------
    basis : torch.Tensor
        Complex sample-by-rank basis. Reconstruct the modulation as
        ``coefficients(indices) @ basis.mT``.
    rank : int
        Number of retained basis directions.

    Notes
    -----
    The three time arrays have identical, nonempty 1D shapes. The three
    tissue tensors have identical 1D shapes and share a device.

    The tabulated approximation uses single precision and discrete frequency
    grids and rank selection; it is not differentiable.

    Examples
    --------
    >>> import torch
    >>> from blochsim.sequence import ReadoutModulation
    >>> modulation = ReadoutModulation(
    ...     [0., 0.001], [0., 0.001], [0., 0.001],
    ...     torch.tensor([0.08]), torch.tensor([float("inf")]),
    ...     torch.tensor([50.]),
    ... )
    >>> (modulation.coefficients(torch.tensor([0])) @ modulation.basis.mT).shape
    torch.Size([1, 2])
    """

    def __init__(
        self,
        echo_offset_s: np.ndarray | list[float],
        unrefocused_s: np.ndarray | list[float],
        precession_s: np.ndarray | list[float],
        t2_s: torch.Tensor,
        t2_prime_s: torch.Tensor,
        frequency_hz: torch.Tensor,
        tolerance: float = 0.01,
    ) -> None:
        tau, since, precession_s = (
            np.asarray(t, dtype=float)
            for t in (echo_offset_s, unrefocused_s, precession_s)
        )
        if (
            tau.ndim != 1
            or not tau.size
            or since.shape != tau.shape
            or precession_s.shape != tau.shape
        ):
            raise ValueError(
                "the three time arrays must be nonempty and have identical 1D shape"
            )
        if (
            t2_s.ndim != 1
            or t2_prime_s.shape != t2_s.shape
            or frequency_hz.shape != t2_s.shape
        ):
            raise ValueError("the three tissue arrays must have identical 1D shape")
        device = frequency_hz.device
        if t2_s.device != device or t2_prime_s.device != device:
            raise ValueError("the tissue arrays must be on the same device")
        if not 0 < tolerance < 1:
            raise ValueError("tolerance must be between zero and one")
        t2_s, t2_prime_s, frequency_hz = (
            values.to(dtype=torch.float32)
            for values in (t2_s, t2_prime_s, frequency_hz)
        )
        relaxation, relaxation_of = torch.unique(
            torch.stack([t2_s, t2_prime_s], dim=1),
            dim=0,
            return_inverse=True,
        )
        self._relaxation_of = relaxation_of
        self._frequency = frequency_hz
        turning = precession_s
        reach = max(float(np.abs(turning).max(initial=0.0)), 1e-6)
        self._step = min(_TABLE_STEP, _TABLED_TURN / reach)
        fitted = min(_SVD_STEP, _FITTED_TURN / reach)
        if frequency_hz.numel():
            low = float(frequency_hz.min())
            high = float(frequency_hz.max())
        else:
            low = high = 0.0
        self._lowest = low - self._step
        steps = math.ceil((high - self._lowest) / self._step) + 2

        def put(values: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(values, dtype=torch.float32, device=device)

        tau_t, since_t, turning_t = put(tau), put(np.abs(since)), put(turning)
        rates = (1.0 / relaxation.double()).float()

        def kernels(r: int, frequencies: torch.Tensor) -> torch.Tensor:
            decay = torch.exp(-rates[r, 0] * tau_t - rates[r, 1] * since_t)
            cycles = torch.remainder(frequencies[None, :] * turning_t[:, None], 1.0)
            return decay[:, None] * torch.exp(-2j * math.pi * cycles)

        columns = []
        for r in range(relaxation.shape[0]):
            held = frequency_hz[relaxation_of == r]
            cells = torch.unique(torch.round((held - low) / fitted))
            columns.append((r, low + fitted * cells))
        width = max(1, _BUDGET // (8 * max(tau.size, 1)))

        def blocks() -> Iterator[torch.Tensor]:
            for r, frequencies in columns:
                for first in range(0, frequencies.numel(), width):
                    yield kernels(r, frequencies[first : first + width])

        basis = _span(blocks, tau.size, tolerance, device)
        self.rank = basis.shape[1]
        self.basis = basis
        self._table = torch.empty(
            (relaxation.shape[0], steps, self.rank),
            dtype=torch.complex64,
            device=device,
        )
        table = self._lowest + self._step * torch.arange(
            steps, dtype=torch.float64, device=device
        )
        for r in range(relaxation.shape[0]):
            for first in range(0, steps, width):
                frequencies = table[first : first + width].float()
                self._table[r, first : first + width] = (
                    kernels(r, frequencies).T @ basis.conj()
                )

    def coefficients(self, indices: torch.Tensor) -> torch.Tensor:
        """Return the modulation coefficients of selected entries.

        Parameters
        ----------
        indices : torch.Tensor
            One-dimensional integer indices into the supplied tissue arrays.

        Returns
        -------
        torch.Tensor
            Complex coefficients of shape ``(len(indices), rank)``.
        """
        position = (self._frequency[indices] - self._lowest) / self._step
        below = torch.floor(position)
        above = (position - below)[:, None]
        relaxation = self._relaxation_of[indices]
        below = below.long()
        return (
            self._table[relaxation, below] * (1.0 - above)
            + self._table[relaxation, below + 1] * above
        )
