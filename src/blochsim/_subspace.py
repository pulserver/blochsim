"""Low-rank temporal basis fitted to a set of signals."""

from __future__ import annotations

__all__ = ["Subspace"]

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class Subspace:
    """Orthonormal temporal basis of a set of signals, for subspace reconstruction.

    The basis holds the leading left singular vectors of a dictionary of
    simulated signals (for example an MR fingerprinting dictionary), so that a
    series of ``contrasts`` images is described by ``rank`` coefficient images.
    :meth:`fit` builds one from signals; :meth:`project` and :meth:`expand`
    move between the contrast and coefficient domains. Instances are immutable.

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
        """Number of basis directions kept."""
        return int(self.basis.shape[-1])

    @property
    def contrasts(self) -> int:
        """Number of contrasts, the length of the time axis the basis spans."""
        return int(self.basis.shape[0])

    @property
    def retained_energy(self) -> float:
        """Fraction of the fitted signals' energy the basis keeps.

        One minus this is the relative squared error of projecting the fitted
        signals onto the basis and back.
        """
        energy = self.singular_values.to(torch.float64).square()
        total = float(energy.sum())
        return 1.0 if total == 0.0 else float(energy[: self.rank].sum()) / total

    @property
    def basis_transposed(self) -> torch.Tensor:
        """The basis conjugate-transposed, ``(rank, contrasts)``: mri-nufft's ``MRISubspace`` layout.

        ``MRISubspace`` expands ``image_t = sum_k conj(modes[k, t]) c_k`` and
        projects ``c_k = sum_t modes[k, t] image_t``, which are :meth:`expand`
        and :meth:`project`. BART's ``pics -B`` and bartorch's ``basis=``
        contract without the conjugate, ``image_t = sum_k B[k, t] c_k``, so
        they take ``basis.mT``; for a real basis the two are the same.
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
            Signals of shape ``(..., contrasts)``. The result is computed in
            the wider of the signals' and the basis's dtypes, on the signals'
            device.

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
        """Fit the leading ``rank`` singular directions of ``signals``.

        The basis is the first ``rank`` left singular vectors of the matrix
        whose columns are the signals; no mean is removed.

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
            If ``rank`` is not positive, or exceeds what the signals span.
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
