"""Magnetization state for user-defined operators."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

__all__ = ["EPGMagnetization"]


@dataclass(frozen=True, init=False)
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

    Parameters
    ----------
    m0 : float or torch.Tensor, default=1.0
        Equilibrium magnetization for each voxel.
    states : int, default=1
        Number of retained configuration orders.
    Fplus, Fminus, Z : torch.Tensor, default=None
        Explicit configuration states instead of equilibrium initialization.
    pool_names : tuple of str, default=None
        Names of represented pools; None selects the water pool.
    slice_positions : torch.Tensor, default=None
        Slice positions.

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
    >>> EPGMagnetization(states=4).Z
    tensor([1.+0.j, 0.+0.j, 0.+0.j, 0.+0.j])
    """

    Fplus: torch.Tensor
    Fminus: torch.Tensor
    Z: torch.Tensor
    pool_names: tuple[str, ...] = ("water",)
    slice_positions: torch.Tensor | None = None
    _context: Any = field(default=None, repr=False, compare=False, kw_only=True)

    def __init__(
        self,
        Fplus: torch.Tensor | None = None,
        Fminus: torch.Tensor | None = None,
        Z: torch.Tensor | None = None,
        pool_names: tuple[str, ...] | None = None,
        slice_positions: torch.Tensor | None = None,
        *,
        m0: Any = 1.0,
        states: int = 1,
        _context: Any = None,
    ):
        if Fplus is None and Fminus is None and Z is None:
            if not isinstance(states, int) or states < 1:
                raise ValueError("states must be a positive integer")
            value = torch.as_tensor(m0)
            if not value.is_floating_point():
                value = value.to(torch.get_default_dtype())
            value = value.to(
                torch.complex128 if value.dtype == torch.float64 else torch.complex64
            )
            Fplus = Fminus = value.new_zeros((*value.shape, states))
            Z = torch.cat((value[..., None], Fplus[..., 1:]), dim=-1)
        elif Fplus is None or Fminus is None or Z is None:
            raise ValueError("provide all three magnetization tensors or none")
        for name, value in (
            ("Fplus", Fplus),
            ("Fminus", Fminus),
            ("Z", Z),
            ("pool_names", ("water",) if pool_names is None else pool_names),
            ("slice_positions", slice_positions),
            ("_context", _context),
        ):
            object.__setattr__(self, name, value)
