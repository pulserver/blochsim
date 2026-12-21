"""Fast spin echo."""

from __future__ import annotations

__all__ = ["FSEModel", "HyperechoModel"]

from collections.abc import Mapping
from typing import Any

import numpy.typing as npt
import torch

from .. import EventHandlers
from .._model import EPGModel
from ..operators import CrushedRefocusing, Excitation, SampleEchoCenter


class FSEModel(EPGModel):
    """Extended phase graph simulation of a fast spin-echo (FSE/TSE/RARE) train.

    One excitation is followed by a series of refocusing pulses separated by
    ``ESP``, with the first pulse at half the echo spacing. The EPG model
    accounts for stimulated and higher-order coherence pathways, including
    those arising from non-180-degree refocusing. Each echo yields one complex
    sample demodulated by the refocusing phase. By default the second repetition
    is recorded after one recovery interval; for steady-state simulations with
    an effective excitation flip angle other than 90 degrees, use
    ``repetitions="auto"``. Different repetition times can be simulated as a batch.

    Parameters
    ----------
    flip : float or array-like
        Refocusing flip angles, in degrees, one per echo; their number sets the
        echo train length.
    ESP : float or array-like
        Echo spacing, in ms.
    phases : float or array-like, default=0.0
        Refocusing phases, in degrees; scalar or one per echo.
    exc_flip : float, default=90.0
        Excitation flip angle, in degrees.
    exc_phase : float, default=90.0
        Excitation phase, in degrees.
    TR : float or array-like, default=1e6
        Repetition time, in ms; sets the longitudinal recovery between trains.
    states : int, default=10
        Number of retained EPG orders, including order zero. Increase until
        the signal converges, particularly for long trains or long-T2 tissue.
    repetitions : int or "auto", default=2
        Number of train repetitions, recording the final one. Use ``"auto"``
        for the steady state when the effective excitation is not 90 degrees.

    Tissue properties
    -----------------
    T1, T2 : float or array-like
        Relaxation times, in ms.
    M0 : float or array-like, default=1.0
        Equilibrium magnetization.
    B1 : float or array-like, default=1.0
        Transmit field, as a fraction of the nominal flip angle.

    Examples
    --------
    .. exec::

        import torch
        from blochsim.models import FSEModel

        sequence = FSEModel(flip=180.0 * torch.ones(128), ESP=2.0, TR=5000.0)
        signal = sequence(T1=1000.0, T2=80.0)

    """

    properties = {"T1": None, "T2": None, "M0": 1.0, "B1": 1.0}
    _protocol_repetitions = True
    handlers = EventHandlers(
        excitation=Excitation, refocusing=CrushedRefocusing, readout=SampleEchoCenter
    )
    states = 10
    # The first playing leaves the longitudinal magnetization the TR recovers
    # to, and the second, which is recorded, starts from it. A 90 degree
    # excitation leaves no longitudinal memory of the train before, so two
    # playings are the steady state; another excitation needs repetitions="auto".
    _repetitions = 2

    def layout(
        self,
        *,
        flip: float | npt.ArrayLike,
        ESP: float | npt.ArrayLike,
        phases: float | npt.ArrayLike = 0.0,
        exc_flip: float = 90.0,
        exc_phase: float = 90.0,
        TR: float | npt.ArrayLike = 1e6,
    ) -> list:
        """Place the excitation, refocusing pulses and ADC samples at their prescribed times."""
        angles = torch.deg2rad(torch.atleast_1d(torch.as_tensor(flip)))
        turns = torch.deg2rad(self._per_event(phases, angles))
        return self._train(angles, turns, turns, ESP, exc_flip, exc_phase)

    def _train(
        self,
        angles: torch.Tensor,
        turns: torch.Tensor,
        demodulation: torch.Tensor,
        ESP: Any,
        exc_flip: float,
        exc_phase: float,
    ) -> list:
        """The excitation, then each refocusing pulse and the echo it forms."""
        # Not tensorized: a scalar spacing keeps the precision the caller
        # gave it, and the echo times are what the whole train is placed by.
        spacing_s = ESP * 1e-3

        parts = [
            (
                0.0,
                self.handlers.excitation(
                    torch.pi / 180.0 * exc_flip, torch.pi / 180.0 * exc_phase
                ),
            )
        ]
        for index in range(angles.shape[-1]):
            echo_s = (index + 1) * spacing_s
            parts.append(
                (
                    echo_s - 0.5 * spacing_s,
                    self.handlers.refocusing(angles[..., index], turns[..., index]),
                )
            )
            parts.append((echo_s, self.handlers.readout(demodulation[..., index])))
        return parts

    def _repetition_s(self, played_s: Any, **protocol: Any) -> Any:
        """Return ``TR`` in seconds, 1e6 ms when not given."""
        del played_s
        return protocol.get("TR", 1e6) * 1e-3

    def _evaluate(self, properties: Mapping[str, Any], **sequence: Any) -> torch.Tensor:
        """Return the signal at every echo.

        Trains with different ``TR`` are simulated separately and stacked along the
        leading axis of ``TR`` and of the per-echo arguments batched with it.
        """
        played = self._played(**sequence)
        repetition = played.get("TR")
        playings = sequence.get(
            "_repetitions", sequence.get("repetitions", self._repetitions)
        )
        if not torch.is_tensor(repetition) or repetition.numel() < 2 or playings == 1:
            return super()._evaluate(properties, **sequence)
        trains = repetition.shape[0]
        batched = {
            name: value
            for name, value in played.items()
            if torch.is_tensor(value) and value.ndim >= 2 and value.shape[0] == trains
        }
        return torch.stack(
            [
                super(FSEModel, self)._evaluate(
                    properties,
                    **{
                        **sequence,
                        **{name: value[train] for name, value in batched.items()},
                        "TR": repetition.reshape(trains, -1)[train, 0],
                    },
                )
                for train in range(trains)
            ]
        )


class HyperechoModel(FSEModel):
    """Hyperecho refocusing train with a symmetric pulse schedule.

    After the central pulse, the first half of the schedule is applied in reverse
    order, with flipped rotation angle and negated RF phase (equivalently,
    angle ``alpha`` at phase ``180 - phi`` degrees). For an ideal central
    180-degree refocusing pulse, this restores the full spin-echo amplitude
    in the absence of relaxation [1]_. All echoes are demodulated at zero
    phase. The output contains 2n + 1 complex echoes for n supplied flip angles.

    Parameters
    ----------
    flip : float or array-like
        Flip angles of the refocusing pulses before the central one, in degrees,
        one per echo.
    ESP : float or array-like
        Echo spacing, in ms.
    phases : float or array-like, default=0.0
        Phases of the refocusing pulses before the central one, in degrees.
    refocusing : float, default=180.0
        Flip angle of the central pulse, in degrees, with zero RF phase.
    exc_flip : float, default=90.0
        Excitation flip angle, in degrees.
    exc_phase : float, default=90.0
        Excitation phase, in degrees.
    TR : float or array-like, default=1e6
        Repetition time, in ms.
    states : int, default=None
        Number of retained EPG orders. By default, determined from the gradient shifts over the complete train.
    repetitions : int or "auto", default=2
        Number of train repetitions. The signal is recorded during the final repetition.

    Tissue properties
    -----------------
    T1, T2 : float or array-like
        Relaxation times, in ms.
    M0 : float or array-like, default=1.0
        Equilibrium magnetization.
    B1 : float or array-like, default=1.0
        Transmit field, as a fraction of the nominal flip angle.

    Notes
    -----
    With a constant flip angle and zero phase in the first half of the train,
    this corresponds to the Hyperecho model in BART's ``epg`` command.

    References
    ----------
    .. [1] Hennig, J., Scheffler, K., "Hyperechoes", Magnetic Resonance in
       Medicine 46.1 (2001), pp. 6-12. https://doi.org/10.1002/mrm.1153

    Examples
    --------
    .. exec::

        import torch
        from blochsim.models import HyperechoModel

        sequence = HyperechoModel(flip=60.0 * torch.ones(5), ESP=10.0)
        signal = sequence(T1=1000.0, T2=80.0)
        print(signal.shape)
    """

    # The hyperecho is brought back from the highest order the first half
    # reached, so the orders are sized from the whole winding.
    states = None

    def layout(
        self,
        *,
        flip: float | npt.ArrayLike,
        ESP: float | npt.ArrayLike,
        phases: float | npt.ArrayLike = 0.0,
        refocusing: float = 180.0,
        exc_flip: float = 90.0,
        exc_phase: float = 90.0,
        TR: float | npt.ArrayLike = 1e6,
    ) -> list:
        """Construct the symmetric refocusing train and place its echo samples."""
        before = torch.deg2rad(torch.atleast_1d(torch.as_tensor(flip)))
        turns = torch.deg2rad(self._per_event(phases, before))
        central = torch.full_like(before[..., :1], torch.pi / 180.0 * refocusing)
        angles = torch.cat([before, central, before.flip(-1)], dim=-1)
        turns = torch.cat(
            [turns, torch.zeros_like(central), torch.pi - turns.flip(-1)], dim=-1
        )
        return self._train(
            angles, turns, torch.zeros_like(turns), ESP, exc_flip, exc_phase
        )
