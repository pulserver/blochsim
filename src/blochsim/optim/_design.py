"""Sequence design: a cost over bounded parameters, minimized by gradient descent.

The cost is a user function of the designed parameters (by keyword) returning
one number; the gradient is reverse-mode autograd through it.
"""

from __future__ import annotations

__all__ = [
    "Bounded",
    "SequenceDesign",
    "SequenceOptimization",
    "crlb",
]

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import torch

from ..sequence._array import as_torch

Limits: TypeAlias = tuple[Any, Any] | None


@dataclass(frozen=True)
class Bounded:
    """Initial value and bounds for an optimization parameter.

    A logit transformation maps the unconstrained optimization variables to
    values within the specified interval.

    Attributes
    ----------
    initial : array-like
        Starting value, in the parameter's units; its shape is the shape the
        cost receives.
    lower, upper : float or array-like
        Limits broadcastable to ``initial``, in the parameter's units, with
        ``lower < upper``; ``initial`` is clamped inside them.

    Examples
    --------
    >>> import torch
    >>> from blochsim.optim import Bounded, SequenceDesign
    >>> design = SequenceDesign(
    ...     lambda flip: (flip**2).sum(), flip=Bounded(torch.full((4,), 30.0), 1.0, 90.0)
    ... )
    >>> design.values["flip"].shape
    torch.Size([4])
    """

    initial: Any
    lower: Any
    upper: Any


@dataclass(frozen=True)
class SequenceOptimization:
    """Result of :meth:`SequenceDesign.minimize`.

    Attributes
    ----------
    parameters : dict
        ``{name: value}`` at the last step, inside their limits.
    loss : torch.Tensor
        Cost at each step.
    """

    parameters: dict[str, torch.Tensor]
    loss: torch.Tensor


class SequenceDesign(torch.nn.Module):
    """Minimize a differentiable objective over sequence parameters.

    Parameters may be optimized directly or represented by :class:`Bounded`
    values to enforce individual interval constraints.

    Parameters
    ----------
    cost : callable
        Called with the designed parameters by keyword; returns a differentiable
        one-element tensor.
    **parameters : Bounded or array-like
        Initial parameter values, passed to the objective by keyword.
        :class:`Bounded` specifies bounds; bare arrays are unbounded.

    Attributes
    ----------
    values : mapping
        Current differentiable, constrained parameter values.

    Raises
    ------
    ValueError
        If no parameter is given, or a lower limit is not below its upper.

    Notes
    -----
    Use the objective to express soft penalties and :class:`Bounded` to
    enforce individual parameter bounds. These bounds alone do not validate
    scanner feasibility or safety of the resulting sequence.

    Examples
    --------
    .. code-block:: python

        design = SequenceDesign(
            sharpness, flip=Bounded(torch.full((8, 120), 120.0), 20.0, 180.0)
        )
        result = design.minimize(iterations=120)
    """

    def __init__(self, cost: Callable[..., torch.Tensor], **parameters: Any) -> None:
        super().__init__()
        if not parameters:
            raise ValueError("a design needs at least one parameter")
        self.cost = cost
        self._limits: dict[str, Limits] = {}
        raw: dict[str, torch.nn.Parameter] = {}
        for name, entry in parameters.items():
            value = as_torch(entry.initial if isinstance(entry, Bounded) else entry)
            limits = (entry.lower, entry.upper) if isinstance(entry, Bounded) else None
            self._limits[name] = limits
            raw[name] = torch.nn.Parameter(_unconstrained(value, limits))
        self.raw = torch.nn.ParameterDict(raw)

    @property
    def values(self) -> dict[str, torch.Tensor]:
        """Return the parameters as passed to the cost, inside their limits.

        Returns
        -------
        dict
            ``{name: tensor}``, differentiable with respect to the optimized variables.
        """
        return {
            name: _constrained(value, self._limits[name])
            for name, value in self.raw.items()
        }

    def __call__(self) -> torch.Tensor:
        """Evaluate the differentiable cost at the current parameters.

        Returns
        -------
        torch.Tensor
            Scalar objective.
        """
        return super().__call__()

    def forward(self) -> torch.Tensor:
        """Evaluate the cost at the current parameters.

        Returns
        -------
        torch.Tensor
            Scalar objective with its autograd graph.

        Raises
        ------
        ValueError
            If the cost does not return one number.
        """
        loss = self.cost(**self.values)
        if loss.numel() != 1:
            raise ValueError("a design cost must return one number")
        return loss

    def minimize(
        self,
        *,
        iterations: int = 200,
        learning_rate: float = 0.05,
        optimizer_factory: Callable[[list[torch.nn.Parameter]], torch.optim.Optimizer]
        | None = None,
        callback: Callable[[int, dict[str, torch.Tensor], torch.Tensor], bool | None]
        | None = None,
    ) -> SequenceOptimization:
        """Optimize the sequence parameters to minimize the objective.

        Parameters
        ----------
        iterations : int, default=200
            Number of updates, at least 1.
        learning_rate : float, default=0.05
            Adam step size on the unconstrained variables, used when
            ``optimizer_factory`` is ``None``. Above 0.
        optimizer_factory : callable, default=None
            Maps the list of unconstrained variables to a
            :class:`torch.optim.Optimizer`. ``None`` is Adam.
        callback : callable, default=None
            Called after each update as ``callback(step, parameters, loss)``
            with detached values; returning ``True`` stops early.

        Returns
        -------
        SequenceOptimization
            Parameters after the last update, inside their limits, and the cost
            before each update. Early stopping shortens the history.

        Raises
        ------
        ValueError
            If ``iterations`` or ``learning_rate`` is not positive.
        """
        if iterations < 1 or learning_rate <= 0:
            raise ValueError("iterations and learning_rate must be positive")
        variables = list(self.raw.values())
        optimizer = (
            torch.optim.Adam(variables, lr=learning_rate)
            if optimizer_factory is None
            else optimizer_factory(variables)
        )
        history = []
        for step in range(iterations):
            optimizer.zero_grad(set_to_none=True)
            loss = self()
            loss.backward()
            optimizer.step()
            history.append(loss.detach())
            if callback is not None and callback(
                step, _detached(self.values), loss.detach()
            ):
                break
        return SequenceOptimization(
            parameters=_detached(self.values), loss=torch.stack(history)
        )


def crlb(
    jacobian: torch.Tensor,
    *,
    noise_variance: float = 1.0,
    singular: Literal["raise", "infinite"] = "raise",
) -> torch.Tensor:
    """Cramér-Rao lower bound on individual parameter variances.

    Parameters
    ----------
    jacobian : torch.Tensor
        ``(..., parameters, samples)`` signal derivatives; real and imaginary parts
        count as separate measurements.
    noise_variance : float, default=1.0
        Variance of the noise per real measurement, in signal units squared.

    singular : {"raise", "infinite"}, default="raise"
        Behaviour where the parameters are not jointly identifiable: raise, or
        return an infinite variance at those entries.

    Returns
    -------
    torch.Tensor
        ``(..., parameters)``, diagonal of the inverse Fisher matrix.

    Raises
    ------
    ValueError
        If the Jacobian has no parameter axis, or ``singular`` is invalid.
    RuntimeError
        If the Fisher matrix is singular and ``singular="raise"``.

    Examples
    --------
    >>> from blochsim.optim import crlb
    >>> from blochsim.models import FSEModel
    >>> sequence = FSEModel(flip=[150.0] * 8, ESP=10.0)
    >>> _, jacobian = sequence(diff=("T2", "M0"), T1=1000.0, T2=80.0, M0=1.0)
    >>> crlb(jacobian, noise_variance=1e-4).shape
    torch.Size([2])
    """
    if jacobian.ndim < 2:
        raise ValueError("a Jacobian is (..., parameters, samples)")
    rows = (
        torch.stack((jacobian.real, jacobian.imag), dim=-1)
        if torch.is_complex(jacobian)
        else jacobian.unsqueeze(-1)
    )
    fisher = torch.einsum("...psc,...qsc->...pq", rows, rows)
    if singular == "raise":
        inverse = torch.linalg.inv(fisher)
        return noise_variance * torch.diagonal(inverse, dim1=-2, dim2=-1).real
    if singular != "infinite":
        raise ValueError(f"singular is 'raise' or 'infinite', got {singular!r}")
    inverse, failed = torch.linalg.inv_ex(fisher)
    bound = noise_variance * torch.diagonal(inverse, dim1=-2, dim2=-1).real
    return bound.masked_fill((failed != 0)[..., None].expand_as(bound), float("inf"))


# %% private module subroutines


def _detached(values: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: value.detach() for name, value in values.items()}


def _unconstrained(value: torch.Tensor, limits: Limits) -> torch.Tensor:
    """The variable whose sigmoid is ``value`` inside ``limits``."""
    if limits is None:
        return value.detach().clone()
    lower, upper = _as_limits(limits, value)
    if bool(torch.any(lower >= upper)):
        raise ValueError("each lower limit must be below its upper limit")
    fraction = ((value - lower) / (upper - lower)).clamp(1e-6, 1 - 1e-6)
    return torch.logit(fraction).detach().clone()


def _constrained(raw: torch.Tensor, limits: Limits) -> torch.Tensor:
    if limits is None:
        return raw
    lower, upper = _as_limits(limits, raw)
    return lower + (upper - lower) * torch.sigmoid(raw)


def _as_limits(
    limits: tuple[Any, Any], reference: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return tuple(
        torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
        for value in limits
    )
