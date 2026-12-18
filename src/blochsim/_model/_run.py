"""One call that simulates any simulator, with or without its Jacobian."""

from __future__ import annotations

__all__ = ["simulate"]

from collections.abc import Sequence
from typing import Any

import torch

from ._state_machine import Simulator


def simulate(
    simulator: Simulator,
    diff: str | Sequence[str] | None = None,
    *,
    device: str | torch.device | None = None,
    **values: Any,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Evaluate a signal model and optionally its tissue-parameter Jacobian.

    Pass the same tissue and protocol parameters accepted by
    :meth:`~blochsim.Simulator.simulate`. Keyword arguments with value ``None``
    are ignored.

    Parameters
    ----------
    simulator : Simulator
        The sequence to simulate, for example ``SPGRSimulator()``.
    diff : str or sequence of str, default=None
        Tissue properties to differentiate with respect to. ``None`` returns
        the signal alone.
    device : str or torch.device, default=None
        Device to run on. ``None`` follows the inputs.
    **values
        Tissue properties and protocol parameters of ``simulator``.

    Returns
    -------
    signal : array-like
        The signal, in the array library the values were given in.
    jacobian : array-like
        Derivatives of the signal with respect to ``diff``, returned only
        when ``diff`` is given; see :meth:`Simulator.jacobian` for its shape.

    Examples
    --------
    >>> from blochsim import simulate
    >>> from blochsim.simulators import SPGRSimulator
    >>> signal = simulate(SPGRSimulator(), flip=13.0, TR=10.0, TE=5.0, T1=1000.0, T2star=30.0)
    """
    given = {name: value for name, value in values.items() if value is not None}
    if device is not None:
        given["device"] = device
    if diff is None:
        return simulator.simulate(**given)
    return simulator.jacobian(diff, **given)
