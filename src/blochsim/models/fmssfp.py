"""Frequency-modulated balanced SSFP."""

from __future__ import annotations

__all__ = ["fmSSFPModel"]

import numpy.typing as npt
import torch

from .._model import SignalModel
from ..operators import Excitation, Sample, SequenceOperator
from ..sequence import EventHandlers
from ._pulses import excitation_factory, per_shot


class fmSSFPModel(SignalModel):
    """Frequency-modulated balanced SSFP (fmSSFP) signal train.

    The phase increment between RF pulses varies linearly over a sweep:
    pulse ``n`` uses an increment of ``pi + 2 pi n / nshots`` radians. This
    sweeps the effective off-resonance by one period (1/TR) of the bSSFP frequency
    response [1]_. Each sample is demodulated by the corresponding RF phase.
    Simulate ``sweeps`` preparation sweeps before recording the last one, as in
    the radial acquisition in [2]_. The output contains one complex sample per
    shot of the recorded sweep. Pulses are instantaneous by default, or sampled
    windowed sincs when a nonzero duration is supplied.

    Parameters
    ----------
    flip : float or array-like
        Flip angle, in degrees; scalar or one per shot of a sweep.
    TR : float
        Repetition time, in ms, pulse centre to pulse centre.
    nshots : int
        Excitations in one sweep.
    sweeps : int, default=1
        Number of preparation sweeps before the recorded sweep.
    TE : float, default=None
        Echo time, in ms, from the pulse centre; ``TR / 2`` when not given.
    pulse_duration : float, default=0.0
        Pulse duration, in ms; zero is an instantaneous rotation. A whole number
        of ``dwell``.
    bandwidth_time : float, default=4.0
        Zero crossings of the Hamming-windowed sinc across a pulse.
    dwell : float, default=0.01
        Hold time of each pulse sample, in ms.
    states : int, default=1
        Number of retained EPG orders. The balanced gradient schedule requires only order zero.
    repetitions : int or "auto", default=1
        Number of repetitions of the complete train; record the final one.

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

    Notes
    -----
    Corresponds to the fmSSFP model in BART's ``epg`` command.

    References
    ----------
    .. [1] Foxall, D. L., "Frequency-modulated steady-state free precession
       imaging", Magnetic Resonance in Medicine 48.3 (2002), pp. 502-508.
       https://doi.org/10.1002/mrm.10225

    .. [2] Roeloffs, V., Rosenzweig, S., Holme, H. C. M., Uecker, M., Frahm,
       J., "Frequency-modulated SSFP with radial sampling and subspace
       reconstruction: A time-efficient alternative to phase-cycled bSSFP",
       Magnetic Resonance in Medicine 81.3 (2019), pp. 1566-1579.
       https://doi.org/10.1002/mrm.27505

    Examples
    --------
    .. exec::

        from blochsim.models import fmSSFPModel

        sequence = fmSSFPModel(flip=30.0, TR=5.0, nshots=100)
        signal = sequence(T1=1000.0, T2=100.0, B0=20.0)
        print(signal.shape)
    """

    properties = {
        "T1": "t1_ms",
        "T2": "t2_ms",
        "M0": "m0",
        "B1": "b1",
        "B0": "b0_hz",
    }
    # A balanced train winds nothing on, so order zero is the whole state.
    handlers = EventHandlers(excitation=Excitation, readout=Sample)
    states = 1

    def layout(
        self,
        *,
        flip: float | npt.ArrayLike,
        TR: float,
        nshots: int,
        sweeps: int = 1,
        TE: float | None = None,
        pulse_duration: float = 0.0,
        bandwidth_time: float = 4.0,
        dwell: float = 0.01,
    ) -> list:
        """Return the sweeps, one sample per shot of the last.

        Raises
        ------
        ValueError
            If the sample falls inside the pulse or after the next one, if ``sweeps``
            is negative, if ``flip`` is neither scalar nor one per shot, or if a pulse
            is not a whole number of samples.
        """
        pulse_s, dwell_s = 1e-3 * pulse_duration, 1e-3 * dwell
        repetition_s = 1e-3 * TR
        echo_s = repetition_s / 2 if TE is None else 1e-3 * TE
        if echo_s < pulse_s / 2 or pulse_s / 2 + echo_s > repetition_s:
            raise ValueError(
                "TE is measured from the centre of the pulse, so it is at least "
                "half the pulse and ends before the next one begins"
            )
        if int(sweeps) < 0:
            raise ValueError(f"sweeps must not be negative, not {sweeps!r}")
        angles = per_shot(flip, nshots)
        pulse = excitation_factory(
            pulse_s,
            dwell_s,
            bandwidth_time=bandwidth_time,
            operator=self.handlers.excitation,
        )

        played = (int(sweeps) + 1) * int(nshots)
        within = torch.arange(played, dtype=torch.float64) % int(nshots)
        increments = torch.pi + 2 * torch.pi * within / int(nshots)
        turns = torch.remainder(torch.cumsum(increments, 0), 2 * torch.pi).tolist()
        recorded = played - int(nshots)

        parts = []
        for shot, turn in enumerate(turns):
            angle = angles[shot % int(nshots)]
            if shot < recorded:
                parts.append(
                    SequenceOperator(pulse(angle, turn), duration_s=repetition_s)
                )
            else:
                parts.append(
                    SequenceOperator(
                        pulse(angle, turn),
                        (pulse_s / 2 + echo_s, self.handlers.readout(turn)),
                        duration_s=repetition_s,
                    )
                )
        return parts
