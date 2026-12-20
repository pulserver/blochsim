"""Magnetization-prepared rapid gradient echo."""

from __future__ import annotations

__all__ = ["MPRAGEModel", "MPNRAGEModel"]

from collections.abc import Mapping
from typing import Any

import numpy.typing as npt
import torch

from .. import EventHandlers
from .._model import EPGModel
from ..operators import AdcRole, Excitation, IdealInversion, SampleThenSpoil


class MPRAGEModel(EPGModel):
    """Magnetization-prepared spoiled gradient-echo model.

    The EPG model simulates one inversion followed by a train of spoiled
    gradient-echo excitations. For MPRAGE, the reference shot represents the
    k-space centre and is marked as acquired. For the recovery curve sampled at every shot, use
    :class:`~blochsim.models.MPNRAGEModel`. Selecting ``record="all"`` returns the
    modeled signal after every excitation without changing the acquisition flags.
    The model does not implement spatial encoding.

    Parameters
    ----------
    TI : float or array-like
        Inversion time, in ms, from the inversion to the reference shot.
    flip : float or array-like
        Excitation flip angle, in degrees; scalar, or one per shot.
    TR : float or array-like
        Repetition time of one readout, in ms; scalar or one per shot.
    nshots : int
        Excitations in the train.
    reference : int, default=None
        Index of the shot ``TI`` is measured to; ``nshots // 2`` when not given.
    sampled : {"reference", "all"}, default="reference"
        Shots marked as acquired in the sequence description: the reference
        shot alone, or every shot.
    phases : float or array-like, default=0.0
        Excitation phases, in degrees; scalar or one per shot.
    states : int, default=1
        Configuration states; only the longitudinal state is carried.
    record : {"all", "acquired"}, default="acquired"
        Return acquired or all modeled samples. A single acquired reference
        shot is scalar per voxel; the full train has a trailing shot axis.

    Tissue properties
    -----------------
    T1 : float or array-like
        Longitudinal relaxation time, in ms.
    M0 : float or array-like, default=1.0
        Equilibrium magnetization.
    B1 : float or array-like, default=1.0
        Transmit field, as a fraction of the nominal flip angle.
    inv_efficiency : float or array-like, default=1.0
        Fraction of a perfect inversion.

    Examples
    --------
    .. exec::

        from blochsim.models import MPRAGEModel

        sequence = MPRAGEModel(TI=500.0, flip=5.0, TR=5.0, nshots=128)
        signal = sequence(T1=(200.0, 1000.0), inv_efficiency=0.95)


    """

    properties = {
        "T1": "t1_ms",
        "M0": "m0",
        "B1": "b1",
        "inv_efficiency": "inversion_efficiency",
    }
    # The train samples at the pulse and spoils after it, so no transverse
    # magnetization survives an interval and no T2 is asked for.
    tissue_defaults = {"T2": 100.0}
    handlers = EventHandlers(
        excitation=Excitation, readout=SampleThenSpoil, inversion=IdealInversion
    )
    states = 1
    record = "acquired"
    receiver = 1j

    def layout(
        self,
        *,
        TI: float | npt.ArrayLike,
        flip: float | npt.ArrayLike,
        TR: float | npt.ArrayLike,
        nshots: int,
        reference: int | None = None,
        sampled: str = "reference",
        phases: float | npt.ArrayLike = 0.0,
    ) -> list:
        """Return the inversion and the train, with the sampled shots acquired.

        Raises
        ------
        ValueError
            If ``nshots`` is not positive, ``reference`` is not one of the
            shots, ``sampled`` is unknown, the inversion time falls before the
            first excitation, or ``flip`` is neither scalar nor one per shot.
        """
        shots = shot_count(nshots)
        before = reference_shot(reference, shots)
        if sampled not in ("reference", "all"):
            raise ValueError(f"sampled must be 'reference' or 'all', not {sampled!r}")
        angles = torch.deg2rad(torch.atleast_1d(torch.as_tensor(flip)))
        if angles.numel() == 1:
            angles = angles.expand(shots)
        elif angles.numel() != shots:
            raise ValueError("flip must be scalar or contain one value per shot")
        turns = torch.deg2rad(self._per_event(phases, angles))
        readout_s = self._per_event(TR, angles) * 1e-3
        inversion_s = TI * 1e-3
        if bool(inversion_s < readout_s[:before].sum()):
            raise ValueError("TI must not precede the first MPRAGE excitation")

        # The inversion time is measured to the reference shot, so the wait after
        # the inversion is what is left once the shots before it have played.
        parts = [
            self.handlers.inversion(duration_s=inversion_s - readout_s[:before].sum())
        ]
        for index in range(shots):
            parts.append(self.handlers.excitation(angles[index], turns[index]))
            if sampled == "all":
                readout = self.handlers.readout(
                    turns[index], duration_s=readout_s[index]
                )
            else:
                acquired = index == before
                readout = self.handlers.readout(
                    turns[index],
                    role=AdcRole.SINGLE if acquired else AdcRole.NON_ACQUIRED,
                    is_echo=acquired,
                    duration_s=readout_s[index],
                )
            parts.append(readout)
        return parts

    def _evaluate(self, properties: Mapping[str, Any], **sequence: Any) -> torch.Tensor:
        """Return the reference shot, or a sample per shot when more are recorded."""
        signal = super()._evaluate(properties, **sequence)
        played = self._played(**sequence)
        one_shot = played.get("sampled", "reference") == "reference"
        if one_shot and sequence.get("record", self.record) != "all":
            return signal[..., 0]
        return signal


class MPNRAGEModel(MPRAGEModel):
    """MPnRAGE recovery curve sampled at every excitation after inversion.

    The model uses the same spoiled gradient-echo evolution as MPRAGE, with
    TI measured to the first excitation and all readouts acquired by default.

    Parameters
    ----------
    flip : float or array-like
        Excitation flip angle in degrees, scalar or one per shot.
    TR : float or array-like
        Time between readouts in ms, scalar or one per shot.
    nshots : int
        Number of excitations in the recovery train.
    TI : float or array-like, default=0.0
        Inversion time in ms to the reference excitation.
    reference : int or None, default=0
        Index of the excitation to which TI is measured.
    sampled : {"reference", "all"}, default="all"
        Mark all shots or solely the reference shot as acquired.
    phases : float or array-like, default=0.0
        Excitation phases in degrees, scalar or one per shot.
    states : int, default=1
        Number of EPG configuration orders.
    record : {"all", "acquired"}, default="acquired"
        Return acquired or all modeled samples.

    Tissue properties
    -----------------
    T1 : float or array-like
        Longitudinal relaxation time in ms.
    M0 : float or array-like, default=1.0
        Equilibrium magnetization.
    B1 : float or array-like, default=1.0
        Transmit field as a fraction of the nominal flip angle.
    inv_efficiency : float or array-like, default=1.0
        Fraction of a perfect inversion.

    Examples
    --------
    >>> from blochsim.models import MPNRAGEModel
    >>> model = MPNRAGEModel(flip=5.0, TR=10.0, nshots=100)
    >>> model(T1=1000.0).shape
    torch.Size([100])
    """

    def layout(
        self,
        *,
        TI: float | npt.ArrayLike = 0.0,
        flip: float | npt.ArrayLike,
        TR: float | npt.ArrayLike,
        nshots: int,
        reference: int | None = 0,
        sampled: str = "all",
        phases: float | npt.ArrayLike = 0.0,
    ) -> list:
        """Place the inversion and the spoiled gradient-echo readout train."""
        return super().layout(
            TI=TI,
            flip=flip,
            TR=TR,
            nshots=nshots,
            reference=reference,
            sampled=sampled,
            phases=phases,
        )

    def _evaluate(self, properties: Mapping[str, Any], **sequence: Any) -> torch.Tensor:
        return super()._evaluate(properties, **{"sampled": "all", **sequence})


# %% shared with MP2RAGE


def shot_count(nshots: Any) -> int:
    """Return ``nshots`` as a positive int.

    Raises
    ------
    ValueError
        If ``nshots`` is not a single positive integer.
    """
    counts = torch.as_tensor(nshots).flatten()
    if counts.numel() != 1:
        raise ValueError("nshots must be the number of excitations in one train")
    total = int(counts.item())
    if total < 1:
        raise ValueError("nshots must be positive")
    return total


def reference_shot(reference: Any, shots: int) -> int:
    """Return the index of the shot an inversion time is measured to.

    Raises
    ------
    ValueError
        If ``reference`` is not one of the ``shots``.
    """
    index = shots // 2 if reference is None else int(reference)
    if not 0 <= index < shots:
        raise ValueError(f"reference must index one of the {shots} shots")
    return index
