"""A spoiled gradient-echo train played with pulses of finite duration."""

from __future__ import annotations

__all__ = ["SPGRTrainModel"]

from collections.abc import Mapping
from typing import Any

import numpy.typing as npt
import torch

from .. import EventHandlers
from .._model import SignalModel
from ..operators import Excitation, Sample, SequenceOperator
from ..sequence import EventAction
from ._pulses import excitation_factory, inversion_parts, per_shot


class SPGRTrainModel(SignalModel):
    """Transient spoiled gradient-echo (SPGR) signal train.

    Excitations are sampled windowed sinc pulses, or instantaneous rotations
    when ``pulse_duration`` is zero. Choose ideal transverse spoiling or RF
    spoiling with an unbalanced gradient that shifts EPG configurations by one
    order per repetition [2]_. An optional inversion prepares the train, as in
    inversion-recovery SPGR for Look-Locker T1 mapping [1]_. The output contains
    one complex sample per shot at ``TE`` after excitation centre.

    Parameters
    ----------
    flip : float or array-like
        Flip angle, in degrees; scalar or one per shot.
    TR : float
        Repetition time, in ms, pulse centre to pulse centre.
    TE : float
        Echo time, in ms, from the pulse centre; at least half the pulse and
        ending before the next pulse.
    nshots : int
        Excitations in the train.
    pulse_duration : float, default=1.0
        Excitation duration, in ms; zero is an instantaneous rotation. A whole
        number of ``dwell``.
    bandwidth_time : float, default=4.0
        Zero crossings of the Hamming-windowed sinc across the pulse.
    inversion : {None, "ideal", "adiabatic"}, default=None
        Preparation: none, an instantaneous inversion scaled by
        ``inv_efficiency``, or a sampled hyperbolic secant.
    inversion_duration : float, default=10.0
        Duration of the adiabatic inversion, in ms.
    inversion_phase : float, default=0.0
        Phase of the adiabatic inversion relative to the first pulse, in degrees.
    spoiler : float, default=0.0
        Time between the inversion and the train, ending in a spoiler, in ms.
    dwell : float, default=0.01
        Hold time of each pulse sample, in ms.
    rf_spoiling : float, default=None
        RF-spoiling phase increment, in degrees: excitation ``n``, from zero, has
        phase ``rf_spoiling * n * (n + 1) / 2``. Ideal spoiling when not given.
    states : int, default=None
        Number of retained EPG orders. The default is one for ideal spoiling,
        or up to one order per repetition within the engine limit for RF spoiling.

    Other Parameters
    ----------------
    T1, T2 : float or array-like
        Relaxation times, in ms.
    M0 : float or array-like, default=1.0
        Equilibrium magnetization.
    B1 : float or array-like, default=1.0
        Transmit field, as a fraction of the nominal flip angle.
    B0 : float or array-like, default=0.0
        Off-resonance, in Hz.
    inv_efficiency : float or array-like, default=1.0
        Fraction of a perfect inversion; scales the ideal inversion.

    Notes
    -----
    Corresponds to BART's transient spoiled GRE and inversion-prepared spoiled GRE models (``FLASH`` and ``IR-FLASH`` options of ``sim``). With instantaneous pulses and sampling at the excitation, the model also corresponds to BART's spoiled GRE ``epg`` model.

    References
    ----------
    .. [1] Deichmann, R., Haase, A., "Quantification of T1 values by SNAPSHOT-
       FLASH NMR imaging", Journal of Magnetic Resonance 96.3 (1992),
       pp. 608-612. https://doi.org/10.1016/0022-2364(92)90347-A

    .. [2] Zur, Y., Wood, M. L., Neuringer, L. J., "Spoiling of transverse
       magnetization in steady-state sequences", Magnetic Resonance in
       Medicine 21.2 (1991), pp. 251-263.
       https://doi.org/10.1002/mrm.1910210210

    Examples
    --------
    .. exec::

        from blochsim.models import SPGRTrainModel

        sequence = SPGRTrainModel(
            flip=8.0, TR=5.0, TE=2.0, nshots=100, inversion="adiabatic"
        )
        signal = sequence(T1=1000.0, T2=100.0)
        print(signal.shape)
    """

    properties = {
        "T1": "t1_ms",
        "T2": "t2_ms",
        "M0": "m0",
        "B1": "b1",
        "B0": "b0_hz",
    }
    # Sized per call by what the spoiling winds; see evaluate().
    handlers = EventHandlers(excitation=Excitation, readout=Sample)
    states = None
    _import_requires_handlers = True

    def layout(
        self,
        *,
        flip: float | npt.ArrayLike,
        TR: float,
        TE: float,
        nshots: int,
        pulse_duration: float = 1.0,
        bandwidth_time: float = 4.0,
        inversion: str | None = None,
        inversion_duration: float = 10.0,
        inversion_phase: float = 0.0,
        spoiler: float = 0.0,
        dwell: float = 0.01,
        rf_spoiling: float | None = None,
    ) -> list:
        """Return the train, one sample per shot.

        Raises
        ------
        ValueError
            If the sample falls inside the pulse or after the next one, if ``flip``
            is neither scalar nor one per shot, or if a pulse is not a whole number
            of samples.
        """
        pulse_s, dwell_s = 1e-3 * pulse_duration, 1e-3 * dwell
        repetition_s, echo_s = 1e-3 * TR, 1e-3 * TE
        if echo_s < pulse_s / 2 or pulse_s / 2 + echo_s > repetition_s:
            raise ValueError(
                "TE is measured from the centre of the pulse, so it is at least "
                "half the pulse and ends before the next one begins"
            )
        angles = per_shot(flip, nshots)
        pulse = excitation_factory(
            pulse_s,
            dwell_s,
            bandwidth_time=bandwidth_time,
            operator=self.handlers.excitation,
        )
        parts = inversion_parts(
            inversion,
            duration_s=1e-3 * inversion_duration,
            phase_rad=torch.deg2rad(torch.as_tensor(inversion_phase)),
            spoiler_s=1e-3 * spoiler,
            dwell_s=dwell_s,
            operator=self.handlers.inversion,
            wait_operator=self.handlers.wait,
        )
        if rf_spoiling is None:
            turns = torch.zeros(angles.shape[0], dtype=torch.float64)
            after = EventAction.SPOIL_AFTER
        else:
            shots = torch.arange(angles.shape[0], dtype=torch.float64)
            increment = torch.deg2rad(torch.as_tensor(rf_spoiling, dtype=torch.float64))
            turns = torch.remainder(increment * shots * (shots + 1) / 2, 2 * torch.pi)
            after = EventAction.SHIFT_AFTER
        for angle, turn in zip(angles.unbind(0), turns.tolist(), strict=True):
            parts.append(
                SequenceOperator(
                    pulse(angle, turn),
                    (
                        pulse_s / 2 + echo_s,
                        self.handlers.readout(turn, action=after),
                    ),
                    duration_s=repetition_s,
                )
            )
        return parts

    def evaluate(self, properties: Mapping[str, Any], **sequence: Any) -> torch.Tensor:
        """Simulate the train using one EPG order under ideal spoiling, or multiple orders under RF spoiling."""
        if (
            self.states is None
            and sequence.get("states") is None
            and self.handlers.readout is Sample
            and self.played(**sequence).get("rf_spoiling") is None
        ):
            sequence = {**sequence, "states": 1}
        return super().evaluate(properties, **sequence)
