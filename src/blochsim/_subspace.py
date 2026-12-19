"""Low-rank temporal basis fitted to a set of signals."""

from __future__ import annotations

__all__ = ["Subspace"]

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class Subspace:
    """Orthonormal temporal basis for subspace reconstruction.

    Compute the leading left singular vectors of a simulated signal dictionary
    with :meth:`fit`. Each signal then has a representation in a smaller set
    of coefficient images instead of one image per contrast. :meth:`project`
    maps contrasts to coefficients and :meth:`expand` reconstructs the signal
    from those coefficients. Instances are immutable.

    Parameters
    ----------
    basis : torch.Tensor
        Orthonormal basis of shape ``(contrasts, rank)``; complex when the
        signals are.
    singular_values : torch.Tensor
        All singular values of the fitted signals, including those not kept.
    dictionary : torch.Tensor, default=None
        Signals the basis was fitted to, of shape ``(atoms, contrasts)``. Set
        by ``blochsim.sequence.simulate_subspace``, not by :meth:`fit`.
    simulation : SimulationResult, default=None
        The recorded simulation the dictionary came from, with its sample
        labels. Set by ``blochsim.sequence.simulate_subspace``.

    Examples
    --------
    >>> import torch
    >>> from blochsim import Subspace
    >>> from blochsim.simulators import FSESimulator
    >>> signals = FSESimulator(flip=[150.0] * 8, ESP=10.0).simulate(
    ...     T1=1000.0, T2=torch.linspace(20.0, 200.0, 50)
    ... )
    >>> subspace = Subspace.fit(signals, rank=3)
    >>> subspace.project(signals).shape
    torch.Size([50, 3])
    """

    basis: torch.Tensor
    singular_values: torch.Tensor
    dictionary: torch.Tensor | None = None
    simulation: Any | None = None

    @property
    def rank(self) -> int:
        """Number of retained basis vectors."""
        return int(self.basis.shape[-1])

    @property
    def contrasts(self) -> int:
        """Number of contrasts, the length of the time axis the basis spans."""
        return int(self.basis.shape[0])

    @property
    def retained_energy(self) -> float:
        """Fraction of total squared signal norm captured by the retained basis.

        One minus this fraction is the relative squared projection error of the
        training signals.
        """
        energy = self.singular_values.to(torch.float64).square()
        total = float(energy.sum())
        return 1.0 if total == 0.0 else float(energy[: self.rank].sum()) / total

    @property
    def basis_transposed(self) -> torch.Tensor:
        """Hermitian transpose of the basis, shape ``(rank, contrasts)``.

        This is the convention used by MRI-NUFFT's ``MRISubspace``. Its expansion
        uses ``image_t = sum_k conj(modes[k, t]) c_k``, and its projection uses
        ``c_k = sum_t modes[k, t] image_t``, consistent with :meth:`expand` and
        :meth:`project`. BART's ``pics -B`` and bartorch's ``basis=`` contract
        without conjugation, ``image_t = sum_k B[k, t] c_k``; pass ``basis.mT``
        to them instead. The two conventions agree for real bases.
        """
        return self.basis.mH.resolve_conj()

    def project(self, signals: torch.Tensor) -> torch.Tensor:
        r"""Project ``signals`` onto the basis, giving ``signals @ basis.conj()``.

        The coefficients are the inner products of each signal with the basis
        vectors, :math:`c_k = \langle b_k, s \rangle = \sum_t \overline{b_{tk}} s_t`,
        so :meth:`expand` returns a signal of the span unchanged.

        Parameters
        ----------
        signals : torch.Tensor
            Signals ``(..., contrasts)``; computed in the wider dtype, on their device.

        Returns
        -------
        torch.Tensor
            ``(..., rank)`` coefficients.
        """
        dtype = torch.promote_types(signals.dtype, self.basis.dtype)
        return signals.to(dtype) @ self.basis.conj().to(dtype).to(signals.device)

    def expand(self, coefficients: torch.Tensor) -> torch.Tensor:
        r"""Expand coefficients to contrasts, giving ``coefficients @ basis.mT``.

        :math:`s_t = \sum_k b_{tk} c_k`, the inverse of :meth:`project` on the
        span of the basis.

        Parameters
        ----------
        coefficients : torch.Tensor
            ``(..., rank)``.

        Returns
        -------
        torch.Tensor
            ``(..., contrasts)``, on the coefficients' device.
        """
        dtype = torch.promote_types(coefficients.dtype, self.basis.dtype)
        return coefficients.to(dtype) @ self.basis.mT.to(dtype).to(coefficients.device)

    @classmethod
    def fit(cls, signals: torch.Tensor, rank: int) -> Subspace:
        """Fit the principal temporal subspace using singular value decomposition.

        The basis comprises the first ``rank`` left singular vectors of the matrix
        whose columns contain the individual signals. The data are not centred.

        Parameters
        ----------
        signals : torch.Tensor
            Signals of shape ``(..., contrasts)``; leading axes are flattened
            into atoms.
        rank : int
            Number of directions to keep.

        Returns
        -------
        Subspace
            The fitted basis.

        Raises
        ------
        ValueError
            If ``rank`` is not positive or exceeds the available subspace dimension.
        """
        if rank < 1:
            raise ValueError(f"rank must be positive, got {rank}")
        flat = torch.as_tensor(signals).reshape(-1, signals.shape[-1])
        if rank > min(flat.shape):
            raise ValueError(
                f"rank={rank} exceeds the signals' dimensions {tuple(flat.shape)}"
            )
        basis, singular_values, _ = torch.linalg.svd(flat.mT, full_matrices=False)
        return cls(basis=basis[:, :rank], singular_values=singular_values)
