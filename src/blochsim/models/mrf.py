"""Unbalanced SSFP MR fingerprinting."""

from __future__ import annotations

__all__ = ["MRFModel"]

from collections.abc import Mapping
from typing import Any

import numpy.typing as npt
import torch

from .. import EventHandlers
from .._model import EPGModel
from ..operators import Excitation, IdealInversion, SampleThenShift


class MRFModel(EPGModel):
    """MR fingerprinting with an unbalanced SSFP (FISP) train.

    An inversion prepares a train of excitations and ADC samples with variable
    flip angles and repetition times. Each TR includes an unbalanced gradient
    that shifts the EPG configuration orders after the ADC. The result is one
    complex sample per excitation, recorded during the final repetition of the
    train.

    Parameters
    ----------
    flip : float or array-like
        Flip angles, in degrees, one per TR; their number sets the train
        length.
    TR : float or array-like
        Repetition time, in ms; scalar or one per TR.
    TI : float or array-like, default=0.0
        Delay from the inversion to the first excitation, in ms.
    phases : float or array-like, default=0.0
        RF phases, in degrees; scalar or one per TR.
    states : int, default=10
        Number of retained EPG orders, including order zero. Increase until
        the signal converges, particularly for long trains or long-T2 tissue.
    repetitions : int or "auto", default=1
        Number of train repetitions. The signal is recorded during the final repetition.

    Tissue properties
    -----------------
    T1, T2 : float or array-like
        Relaxation times, in ms.
    M0 : float or array-like, default=1.0
        Equilibrium magnetization.
    B1 : float or array-like, default=1.0
        Transmit field, as a fraction of the nominal flip angle.
    inv_efficiency : float or array-like, default=1.0
        Fraction of a perfect inversion.

    Examples
    --------
    .. exec::

        import torch
        from blochsim.models import MRFModel

        sequence = MRFModel(
            flip=torch.linspace(5.0, 60.0, 1000), TR=10.0, states=20
        )
        signal = sequence(T1=1000.0, T2=80.0, inv_efficiency=0.95)

    """

    properties = {
        "T1": None,
        "T2": None,
        "M0": 1.0,
        "B1": 1.0,
        "inv_efficiency": 1.0,
    }
    _protocol_repetitions = True
    handlers = EventHandlers(
        excitation=Excitation, readout=SampleThenShift, inversion=IdealInversion
    )
    states = 10
    _receiver = 1j

    def layout(
        self,
        *,
        flip: float | npt.ArrayLike,
        TR: float | npt.ArrayLike,
        TI: float | npt.ArrayLike = 0.0,
        phases: float | npt.ArrayLike = 0.0,
    ) -> list:
        """Return the train: inversion, then an excitation and a readout per TR."""
        angles = torch.deg2rad(torch.atleast_1d(torch.as_tensor(flip)))
        turns = torch.deg2rad(self._per_event(phases, angles))
        spacing_s = self._per_event(TR, angles) * 1e-3

        parts = [self.handlers.inversion(duration_s=TI * 1e-3)]
        for index in range(angles.numel()):
            parts.append(self.handlers.excitation(angles[index], turns[index]))
            parts.append(
                self.handlers.readout(turns[index], duration_s=spacing_s[index])
            )
        return parts

    def _evaluate(self, properties: Mapping[str, Any], **sequence: Any) -> torch.Tensor:
        """Return the signal sampled during the final repetition of the train."""
        signal = super()._evaluate(properties, **sequence)
        played = self._played(**sequence)
        echoes = torch.atleast_1d(played["flip"]).shape[-1]
        return signal[..., -echoes:]
