"""Forward simulation of an MR signal model."""

from __future__ import annotations

__all__ = ["Simulator", "simulate"]

from collections.abc import Sequence
from typing import Any

import torch

from ._state_machine import SignalModel


class Simulator:
    """Simulate a signal model, with optional tissue derivatives.

    Parameters
    ----------
    model : SignalModel
        The acquisition to evaluate. It owns protocol and execution settings.

    Examples
    --------
    >>> from blochsim import Simulator
    >>> from blochsim.models import SPGRModel
    >>> model = SPGRModel(flip=13.0, TR=10.0, TE=5.0)
    >>> signal = Simulator(model).simulate(T1=1000.0, T2star=30.0)
    """

    def __init__(self, model: SignalModel) -> None:
        self.model = model

    def simulate(
        self,
        diff: str | Sequence[str] | None = None,
        *,
        device: str | torch.device | None = None,
        **values: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Evaluate the signal and optionally its tissue-parameter Jacobian.

        Parameters
        ----------
        diff : str or sequence of str, default=None
            Tissue properties to differentiate; None returns only the signal.
        device : str or torch.device, default=None
            Device to run on. None follows the inputs.
        **values
            Model arguments. None values are ignored.

        Returns
        -------
        signal : array-like
            Predicted signal in the input array library.
        jacobian : array-like
            Returned when diff is specified, as for SignalModel.jacobian.
        """
        given = {name: value for name, value in values.items() if value is not None}
        if device is not None:
            given["device"] = device
        if diff is None:
            return self.model(**given)
        return self.model.jacobian(diff, **given)


def simulate(
    model: SignalModel,
    diff: str | Sequence[str] | None = None,
    *,
    device: str | torch.device | None = None,
    **values: Any,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate a model, optionally returning its tissue Jacobian.

    Parameters
    ----------
    model : SignalModel
        Acquisition to evaluate.
    diff : str or sequence of str, default=None
        Names of the tissue properties to differentiate.
    device : str or torch.device, default=None
        Device to run on. None follows the inputs.
    **values
        Model arguments; values of None are ignored.

    Returns
    -------
    signal : array-like
        Predicted signal in the input array library.
    jacobian : array-like
        Returned when diff is specified, as for SignalModel.jacobian.

    Examples
    --------
    >>> from blochsim import simulate
    >>> from blochsim.models import SPGRModel
    >>> signal = simulate(SPGRModel(), flip=13.0, TR=10.0, TE=5.0, T1=1000.0, T2star=30.0)
    """
    return Simulator(model).simulate(diff=diff, device=device, **values)
