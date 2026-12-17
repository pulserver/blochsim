"""Diffusion-weighted signal attenuation, in closed form."""

from __future__ import annotations

__all__ = ["DiffusionSimulator"]

from collections.abc import Mapping
from typing import Any

import numpy.typing as npt
import torch

from .._model import Simulator

#: The six unique entries of a diffusion tensor, in the order the b-matrix
#: weights them.
TENSOR = ("Dxx", "Dyy", "Dzz", "Dxy", "Dxz", "Dyz")


class DiffusionSimulator(Simulator):
    """Analytic Gaussian-diffusion signal attenuation.

    For isotropic diffusion, the model is ``M0 exp(-b D)`` [1]_. With
    ``directions`` it uses the diffusion tensor and attenuation
    ``M0 exp(-b g^T D g)`` for unit gradient directions ``g``. The diffusion
    coefficients are supplied in µm²/ms and b-values in s/mm², with unit
    conversion applied internally. The signal is real; relaxation is not modelled
    and ``M0`` is the signal at b = 0.

    Parameters
    ----------
    b : float or array-like
        b-values, in s/mm^2.
    directions : array-like, default=None
        Unit gradient directions of shape ``(len(b), 3)``, one per b-value; selects
        the tensor model.

    Other Parameters
    ----------------
    D : float or array-like
        Apparent diffusion coefficient, in um^2/ms; read when ``directions`` is
        not given.
    Dxx, Dyy, Dzz, Dxy, Dxz, Dyz : float or array-like, default=0.0
        Entries of the diffusion tensor, in um^2/ms; read when ``directions`` is
        given.
    M0 : float or array-like, default=1.0
        Signal at ``b = 0``.

    References
    ----------
    .. [1] Stejskal, E. O., Tanner, J. E., "Spin diffusion measurements: spin
       echoes in the presence of a time-dependent field gradient", The Journal
       of Chemical Physics 42.1 (1965), pp. 288-292.
       https://doi.org/10.1063/1.1695690

    Examples
    --------
    .. exec::

        from blochsim.simulators import DiffusionSimulator

        sequence = DiffusionSimulator(b=(0.0, 500.0, 1000.0, 2000.0))
        signal = sequence.simulate(D=(0.8, 3.0))
        print(signal.shape)
    """

    properties = {
        "D": None,
        "M0": None,
        **dict.fromkeys(TENSOR),
    }

    def evaluate(self, properties: Mapping[str, Any], **sequence: Any) -> torch.Tensor:
        """Return the closed-form signal."""
        return self._signal(properties, **self.tensors(**self.played(**sequence)))

    def _signal(
        self,
        properties: Mapping[str, Any],
        *,
        b: float | npt.ArrayLike,
        directions: npt.ArrayLike | None = None,
    ) -> torch.Tensor:
        """Return the signal at each b-value.

        Raises
        ------
        ValueError
            If ``directions`` is not one row of three per b-value.
        """
        held = self.with_contrast_axis(properties, b)
        # 1 s/mm^2 times 1 um^2/ms is 1e-3.
        weight = b * 1e-3
        if directions is None:
            exponent = weight * held["D"]
        else:
            g = torch.as_tensor(directions).to(weight.dtype)
            if g.shape != (*weight.shape, 3):
                raise ValueError(
                    f"directions must be {(*weight.shape, 3)}, one per b-value, "
                    f"got {tuple(g.shape)}"
                )
            x, y, z = g.unbind(-1)
            columns = (x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z)
            exponent = sum(
                weight * column * held.get(name, 0.0)
                for name, column in zip(TENSOR, columns, strict=True)
            )
        return held.get("M0", 1.0) * torch.exp(-exponent)
