"""Magnetization state for user-defined operators."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

__all__ = ["EPGMagnetization"]


@dataclass(frozen=True)
class EPGMagnetization:
    """EPG magnetization at an operator boundary.

    The three complex tensors have shape ``(*voxel_shape, states)``. The
    final axis is the nonnegative configuration order. Multiple exchanging
    pools add a pool axis before the order axis, and slice integration adds
    a position axis before the pool axis (if present). ``Fplus[..., 0]``
    is the observable transverse magnetization and ``Z[..., 0]`` is
    the longitudinal magnetization. The state includes the equilibrium
    magnetization scale.

    Custom operators return a new state rather than mutating its tensors in
    place, so that automatic differentiation can trace the operation.

    Attributes
    ----------
    Fplus, Fminus, Z : torch.Tensor
        Positive and negative transverse and longitudinal configuration states.
        The final semisolid pool, if present, has zero transverse states.
    pool_names : tuple of str
        Pool labels in native order: water, b through e, and bound if present.
        The pool axis is omitted when only water is present.
    slice_positions : torch.Tensor or None
        Slice positions in units of slice thickness, or None without a slice
        position axis.

    Examples
    --------
    >>> from blochsim.magnetization import EPGMagnetization
    >>> EPGMagnetization.equilibrium(states=4).Z
    tensor([1.+0.j, 0.+0.j, 0.+0.j, 0.+0.j])
    """

    Fplus: torch.Tensor
    Fminus: torch.Tensor
    Z: torch.Tensor
    pool_names: tuple[str, ...] = ("water",)
    slice_positions: torch.Tensor | None = None
    _context: Any = field(default=None, repr=False, compare=False, kw_only=True)

    @classmethod
    def equilibrium(cls, m0: Any = 1.0, *, states: int = 1) -> EPGMagnetization:
        """Initialize a state at thermal equilibrium.

        Parameters
        ----------
        m0 : float or torch.Tensor, default=1.0
            Equilibrium magnetization for each voxel.
        states : int, default=1
            Number of retained configuration orders.

        Returns
        -------
        EPGMagnetization
            State at thermal equilibrium.
        """
        if not isinstance(states, int) or states < 1:
            raise ValueError("states must be a positive integer")
        value = torch.as_tensor(m0)
        if not value.is_floating_point():
            value = value.to(torch.get_default_dtype())
        value = value.to(
            torch.complex128 if value.dtype == torch.float64 else torch.complex64
        )
        zero = value.new_zeros((*value.shape, states))
        z = torch.cat((value[..., None], zero[..., 1:]), dim=-1)
        return cls(zero, zero, z)
