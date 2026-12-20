"""Low-rank temporal basis fitted to a set of signals."""

from __future__ import annotations

__all__ = ["Subspace"]

from dataclasses import dataclass, field

import torch


def _energy(values: torch.Tensor) -> torch.Tensor:
    """Sum squared magnitudes in double precision."""
    return values.abs().square().sum(dtype=torch.float64)


@dataclass(frozen=True, init=False)
class Subspace:
    """Orthonormal temporal basis for subspace reconstruction.

    Compute the leading left singular vectors of a simulated signal dictionary
    at construction. Each signal then has a representation in a smaller set
    of coefficient images instead of one image per contrast. :meth:`project`
    maps contrasts to coefficients and :meth:`expand` reconstructs the signal
    from those coefficients. Instances are immutable.

    Parameters
    ----------
    signals : torch.Tensor
        Signals of shape (..., contrasts).
    rank : int, default=None
        Fixed retained rank.
    tolerance : float, default=None
        Target relative Frobenius residual, instead of a fixed rank.
    max_rank : int, default=None
        Maximum rank for a tolerance-driven fit.

    Attributes
    ----------
    basis : torch.Tensor
        Orthonormal basis of shape (contrasts, rank).
    singular_values : torch.Tensor or None
        Singular values of the decomposition. None for an imported basis
        without a singular-value spectrum.
    rank : int
        Number of retained basis vectors.
    contrasts : int
        Number of contrasts in the original signals.
    retained_energy : float or None
        Fraction of squared signal norm captured by the basis, or None
        when importing a basis without singular values.
    basis_transposed : torch.Tensor
        Hermitian transpose of the basis, in MRI-NUFFT convention.
        For BART and bartorch use basis.mT instead.

    Examples
    --------
    >>> import torch
    >>> from blochsim import Subspace
    >>> from blochsim.models import FSEModel
    >>> signals = FSEModel(flip=[150.0] * 8, ESP=10.0)(
    ...     T1=1000.0, T2=torch.linspace(20.0, 200.0, 50)
    ... )
    >>> subspace = Subspace(signals, rank=3)
    >>> subspace.project(signals).shape
    torch.Size([50, 3])
    """

    basis: torch.Tensor
    singular_values: torch.Tensor | None
    _total_energy: torch.Tensor | None = field(default=None, repr=False, compare=False)

    @property
    def rank(self) -> int:
        """Number of retained basis vectors."""
        return int(self.basis.shape[-1])

    @property
    def contrasts(self) -> int:
        """Number of contrasts, the length of the time axis the basis spans."""
        return int(self.basis.shape[0])

    @property
    def retained_energy(self) -> float | None:
        """Fraction of total squared signal norm captured by the retained basis.

        One minus this fraction is the relative squared projection error of the
        training signals. For a randomized fit, this is a conservative estimate
        from the singular values of the projected dictionary.
        """
        if self.singular_values is None:
            return None
        energy = self.singular_values.to(torch.float64).square()
        total = float(
            energy.sum() if self._total_energy is None else self._total_energy
        )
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

    def __init__(
        self,
        signals: torch.Tensor,
        rank: int | None = None,
        *,
        tolerance: float | None = None,
        max_rank: int | None = None,
    ) -> None:
        """Fit the principal temporal subspace using singular value decomposition.

        The basis comprises the first ``rank`` left singular vectors of the matrix
        whose columns contain the individual signals. The data are not centred.
        Specify either a fixed rank or a target relative Frobenius residual.
        A tolerance-driven fit with a small rank cap uses randomized SVD to
        avoid decomposing the full dictionary.

        Parameters
        ----------
        signals : torch.Tensor
            Signals of shape ``(..., contrasts)``; leading axes are flattened
            into atoms.
        rank : int or None, default=None
            Number of directions to keep. Required for a fixed-rank fit.
        tolerance : float or None, default=None
            Relative Frobenius residual to target, used instead of ``rank``.
        max_rank : int or None, default=None
            Maximum retained rank; None uses the available rank.
            The tolerance may remain unmet at the cap.

        Returns
        -------
        Subspace
            The fitted basis.

        Raises
        ------
        ValueError
            If the rank or tolerance selection is invalid.
        """
        flat = torch.as_tensor(signals).reshape(-1, signals.shape[-1])
        if tolerance is not None:
            if rank is not None or not 0 < tolerance < 1:
                raise ValueError(
                    "specify either rank or a tolerance between zero and one"
                )
            cap = (
                min(flat.shape) if max_rank is None else min(max_rank, min(flat.shape))
            )
            if cap < 1:
                raise ValueError("max_rank and signal dimensions must be positive")
            basis, singular_values, total = self._fit_tolerance(flat, tolerance, cap)
            self._set(basis, singular_values, total)
            return
        if max_rank is not None or rank is None:
            raise ValueError("specify rank, or tolerance with an optional max_rank")
        if rank < 1:
            raise ValueError(f"rank must be positive, got {rank}")
        if rank > min(flat.shape):
            raise ValueError(
                f"rank={rank} exceeds the signals' dimensions {tuple(flat.shape)}"
            )
        basis, singular_values, _ = torch.linalg.svd(flat.mT, full_matrices=False)
        self._set(basis[:, :rank], singular_values, None)

    @staticmethod
    def _fit_tolerance(
        flat: torch.Tensor, tolerance: float, cap: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fit row signals without storing the full left singular vectors."""
        if min(flat.shape) <= 4 * cap:
            _, singular_values, vh = torch.linalg.svd(flat, full_matrices=False)
        else:
            q = min(cap + 8, min(flat.shape))
            generator = torch.Generator(device=flat.device).manual_seed(0)
            probe = torch.randn(
                (flat.shape[1], q),
                dtype=flat.dtype,
                device=flat.device,
                generator=generator,
            )
            found = torch.linalg.qr(flat @ probe).Q
            for _ in range(2):
                found = torch.linalg.qr(flat @ (flat.mH @ found)).Q
            _, singular_values, vh = torch.linalg.svd(
                found.mH @ flat, full_matrices=False
            )
        total = _energy(flat)
        residual = 1.0 - torch.cumsum(
            singular_values.double() ** 2, 0
        ) / total.clamp_min(1e-300)
        rank = int(torch.count_nonzero(residual > tolerance**2)) + 1
        rank = max(1, min(rank, cap, singular_values.numel()))
        return vh[:rank].mT, singular_values, total

    def _set(
        self,
        basis: torch.Tensor,
        singular_values: torch.Tensor | None,
        total_energy: torch.Tensor | None,
    ) -> None:
        object.__setattr__(self, "basis", basis)
        object.__setattr__(self, "singular_values", singular_values)
        object.__setattr__(self, "_total_energy", total_energy)

    @classmethod
    def from_basis(
        cls, basis: torch.Tensor, *, singular_values: torch.Tensor | None = None
    ) -> Subspace:
        """Import an existing orthonormal temporal basis.

        Parameters
        ----------
        basis : torch.Tensor
            Orthonormal matrix of shape (contrasts, rank).
        singular_values : torch.Tensor, default=None
            Full singular-value spectrum, when available.

        Returns
        -------
        Subspace
            Subspace with the supplied basis.
        """
        basis = torch.as_tensor(basis)
        if basis.ndim != 2 or not 1 <= basis.shape[-1] <= basis.shape[0]:
            raise ValueError("basis must have shape (contrasts, rank)")
        if singular_values is not None:
            singular_values = torch.as_tensor(singular_values)
            if singular_values.ndim != 1 or singular_values.numel() < basis.shape[-1]:
                raise ValueError("singular values must include all retained directions")
        result = object.__new__(cls)
        result._set(basis, singular_values, None)
        return result
