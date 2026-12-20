"""MP2RAGE, in closed form and as the train it stands for."""

from __future__ import annotations

__all__ = ["MP2RAGEModel", "MP2RAGETrainModel"]

from collections.abc import Mapping
from typing import Any

import numpy.typing as npt
import torch

from .. import EventHandlers
from .._model import SignalModel
from ..operators import Excitation, IdealInversion, SampleThenSpoil
from ..sequence import AdcRole
from .mprage import reference_shot, shot_count


class MP2RAGETrainModel(SignalModel):
    """Event-based MP2RAGE with two spoiled gradient-echo blocks.

    An inversion is followed by two spoiled gradient-echo blocks, with an
    inversion time measured to the reference shot of each block. With ideal
    spoiling, only longitudinal magnetization persists between excitations,
    and the train can be evaluated event by event. The default simulation
    records the two reference samples. Their normalized combination cancels
    a common multiplicative receive bias [1]_.

    Use ``record="all"`` to record every sample. Specify a fixed repetition
    count to simulate from equilibrium, or ``"auto"`` for the steady state.

    Parameters
    ----------
    TI : array-like
        The two inversion times, in ms, each from the inversion to the sampled
        shot of its block.
    flip : float or array-like
        Excitation flip angle, in degrees; scalar, or one per block.
    TR : float or array-like
        Repetition time of one readout, in ms.
    TRinv : float or array-like
        Time between successive inversions, in ms.
    nshots : int
        Excitations per block.
    reference : int, default=None
        Index, within each block, of the sampled shot ``TI`` is measured to;
        ``nshots // 2`` when not given.
    phases : float or array-like, default=0.0
        Excitation phases, in degrees; scalar, or one per block. The receiver
        follows the excitation phase, so the samples do not depend on them.
    states : int, default=1
        Configuration states; only the longitudinal state is carried.
    repetitions : int or "auto", default="auto"
        Number of inversion blocks simulated, with the final block recorded;
        ``"auto"`` uses the steady state.
    record : {"all", "acquired"}, default="acquired"
        Return the two acquired reference samples or all modeled samples
        (a trailing axis of length ``2 * nshots``).

    Other Parameters
    ----------------
    T1 : float or array-like
        Longitudinal relaxation time, in ms.
    M0 : float or array-like, default=1.0
        Equilibrium magnetization.
    B1 : float or array-like, default=1.0
        Transmit field, as a fraction of the nominal flip angle.
    inv_efficiency : float or array-like, default=1.0
        Fraction of a perfect inversion.

    References
    ----------
    .. [1] Marques, J. P., Kober, T., Krueger, G., van der Zwaag, W., Van de
       Moortele, P.-F., Gruetter, R., "MP2RAGE, a self bias-field corrected
       sequence for improved segmentation and T1-mapping at high field",
       NeuroImage 49.2 (2010), pp. 1271-1281.
       https://doi.org/10.1016/j.neuroimage.2009.10.002

    Examples
    --------
    .. exec::

        from blochsim.models import MP2RAGETrainModel

        sequence = MP2RAGETrainModel(
            TI=(500.0, 1500.0),
            flip=5.0,
            TR=5.0,
            TRinv=3000.0,
            nshots=128,
        )
        signal = sequence(T1=(200.0, 1000.0), inv_efficiency=0.95)

    """

    properties = {
        "T1": "t1_ms",
        "M0": "m0",
        "B1": "b1",
        "inv_efficiency": "inversion_efficiency",
    }
    # Both blocks spoil after each readout, so nothing transverse survives
    # an interval and no T2 is asked for.
    tissue_defaults = {"T2": 100.0}
    handlers = EventHandlers(
        excitation=Excitation, readout=SampleThenSpoil, inversion=IdealInversion
    )
    states = 1
    repetitions = "auto"
    record = "acquired"
    receiver = 1j

    def layout(
        self,
        *,
        TI: npt.ArrayLike,
        flip: float | npt.ArrayLike,
        TR: float | npt.ArrayLike,
        TRinv: float | npt.ArrayLike,
        nshots: int,
        reference: int | None = None,
        phases: float | npt.ArrayLike = 0.0,
    ) -> list:
        """Return one inversion followed by two blocks of readouts.

        Raises
        ------
        ValueError
            If an inversion time falls before its block's first excitation, or if
            the second block does not fit inside ``TRinv``.
        """
        angle = torch.deg2rad(_shared_or_two(torch.as_tensor(flip)))
        turn = torch.deg2rad(_shared_or_two(self.per_event(phases, angle)))
        shots = shot_count(nshots)
        before = reference_shot(reference, shots)
        after = shots - before
        readout_s = torch.as_tensor(TR).flatten()[0] * 1e-3
        inversion_s = torch.as_tensor(TI).flatten() * 1e-3
        block_s = torch.as_tensor(TRinv).flatten()[0] * 1e-3

        # The same three free-recovery waits the closed form takes: to the
        # first block's sampled shot, between the blocks, and to the end.
        waits = (
            inversion_s[0] - before * readout_s,
            inversion_s[1] - inversion_s[0] - (after + before) * readout_s,
            block_s - inversion_s[1] - after * readout_s,
        )
        for wait, complaint in zip(waits, _COMPLAINTS, strict=False):
            if bool(wait < 0):
                raise ValueError(complaint)

        parts = [self.handlers.inversion(duration_s=waits[0])]
        for block in (0, 1):
            if block:
                parts.append(self.handlers.wait(waits[1]))
            for index in range(shots):
                sampled = index == before
                parts.append(self.handlers.excitation(angle[block], turn[block]))
                parts.append(
                    self.handlers.readout(
                        turn[block],
                        role=AdcRole.SINGLE if sampled else AdcRole.NON_ACQUIRED,
                        is_echo=sampled,
                        duration_s=readout_s,
                    )
                )
        parts.append(self.handlers.wait(waits[2]))
        return parts


class MP2RAGEModel(SignalModel):
    """Closed-form MP2RAGE steady-state signal at the two reference shots.

    An inversion is followed by two spoiled gradient-echo blocks, with an
    inversion time measured to the reference shot of each block. With ideal
    spoiling, only longitudinal magnetization persists between excitations,
    so the steady state can be computed analytically. The default simulation
    returns the two signed real reference samples. Their normalized combination
    cancels a common multiplicative receive bias [1]_.

    For transient magnetization, additional EPG physics or the full readout
    train, use :class:`MP2RAGETrainModel`.

    Parameters
    ----------
    TI : array-like
        The two inversion times, in ms, each from the inversion to the sampled
        shot of its block.
    flip : float or array-like
        Excitation flip angle, in degrees; scalar, or one per block.
    TR : float or array-like
        Repetition time of one readout, in ms.
    TRinv : float or array-like
        Time between successive inversions, in ms.
    nshots : int
        Excitations per block.
    reference : int, default=None
        Index, within each block, of the sampled shot ``TI`` is measured to;
        ``nshots // 2`` when not given.
    phases : float or array-like, default=0.0
        Excitation phases, in degrees; scalar, or one per block. The receiver
        follows the excitation phase, so the samples do not depend on them.

    Other Parameters
    ----------------
    T1 : float or array-like
        Longitudinal relaxation time, in ms.
    M0 : float or array-like, default=1.0
        Equilibrium magnetization.
    B1 : float or array-like, default=1.0
        Transmit field, as a fraction of the nominal flip angle.
    inv_efficiency : float or array-like, default=1.0
        Fraction of a perfect inversion.

    References
    ----------
    .. [1] Marques, J. P., Kober, T., Krueger, G., van der Zwaag, W., Van de
       Moortele, P.-F., Gruetter, R., "MP2RAGE, a self bias-field corrected
       sequence for improved segmentation and T1-mapping at high field",
       NeuroImage 49.2 (2010), pp. 1271-1281.
       https://doi.org/10.1016/j.neuroimage.2009.10.002

    Examples
    --------
    .. exec::

        from blochsim.models import MP2RAGEModel

        sequence = MP2RAGEModel(
            TI=(500.0, 1500.0),
            flip=5.0,
            TR=5.0,
            TRinv=3000.0,
            nshots=128,
        )
        signal = sequence(T1=(200.0, 1000.0), inv_efficiency=0.95)

    """

    properties = {
        "T1": "t1_ms",
        "M0": "m0",
        "B1": "b1",
        "inv_efficiency": "inversion_efficiency",
    }
    states = 1
    repetitions = "auto"
    record = "acquired"

    def _invoke(self, properties: Mapping[str, Any], **sequence: Any) -> torch.Tensor:
        if (
            sequence.get("repetitions", self.repetitions) != "auto"
            or sequence.get("record", self.record) not in ("acquired", "echo")
            or sequence.get("states", self.states) != 1
            or self.rf_definitions != SignalModel.rf_definitions
            or self.shims
            or self.across_slice is not None
            or sequence.get("across_slice") is not None
            or self.slice_position_m is not None
            or self.voxel_size_m is not None
            or self.crusher_dephasing_rad != 0.0
        ):
            raise ValueError(
                "use MP2RAGETrainModel for event-based simulation settings"
            )
        return super()._invoke(properties, **sequence)

    def evaluate(
        self,
        properties: Mapping[str, Any],
        *,
        TI: npt.ArrayLike,
        flip: float | npt.ArrayLike,
        TR: float | npt.ArrayLike,
        TRinv: float | npt.ArrayLike,
        nshots: int,
        reference: int | None = None,
        phases: float | npt.ArrayLike = 0.0,
    ) -> torch.Tensor:
        """Return the two sampled magnetizations along a trailing axis."""
        del phases
        radians = torch.pi / 180.0
        transmit = properties.get("B1", 1.0)
        angle = [transmit * value for value in _shared_or_two(radians * flip)]
        shots = shot_count(nshots)
        before = reference_shot(reference, shots)
        after = shots - before
        inversion_s = TI.flatten() * 1e-3
        readout_s = TR * 1e-3
        block_s = TRinv * 1e-3

        efficiency = properties.get("inv_efficiency", 1.0)
        rate = 1e3 / properties["T1"]

        # The three waits the magnetization recovers through freely: before the
        # first block, between the two, and after the second.
        waits = (
            inversion_s[0] - before * readout_s,
            inversion_s[1] - inversion_s[0] - (after + before) * readout_s,
            block_s - inversion_s[1] - after * readout_s,
        )
        for wait, complaint in zip(waits, _COMPLAINTS, strict=True):
            if bool(torch.any(wait < 0)):
                raise ValueError(complaint)
        held = [torch.exp(-rate * wait) for wait in waits]
        shot = torch.exp(-rate * readout_s)
        turn = [torch.cos(value) for value in angle]

        # The steady state one whole block leaves behind, which is what the
        # inversion of the next block acts on.
        settled = _through_shots(1 - held[0], turn[0], shot, shots)
        settled = settled * held[1] + (1 - held[1])
        settled = _through_shots(settled, turn[1], shot, shots)
        settled = settled * held[2] + (1 - held[2])
        settled = settled / (
            1
            + efficiency
            * held[0]
            * held[1]
            * held[2]
            * (turn[0] * shot * turn[1] * shot) ** shots
        )

        # The first block reads what the inversion left, driven down over the
        # readouts before its centre.
        driven = _through_shots(
            -efficiency * settled * held[0] + (1 - held[0]), turn[0], shot, before
        )
        first = torch.sin(angle[0]) * driven

        # The second reads what the rest of the first block, the wait between
        # them and its own leading readouts leave.
        driven = _through_shots(driven, turn[0], shot, after)
        driven = _through_shots(driven * held[1] + (1 - held[1]), turn[1], shot, before)
        second = torch.sin(angle[1]) * driven

        # Both blocks carry the voxel shape and the signal is (..., voxel,
        # block), so one trailing axis lines the density up with them.
        density = properties.get("M0", 1.0)
        if torch.is_tensor(density):
            density = density[..., None]
        return density * torch.stack((first, second), dim=-1)


# %% private module subroutines


def _through_shots(
    held: Any, turn: torch.Tensor, shot: torch.Tensor, count: Any
) -> torch.Tensor:
    """Return what ``count`` spoiled readouts leave of what they find.

    Each readout tips the longitudinal magnetization down by ``turn`` and lets
    it recover by ``shot``, which drives whatever it started from towards a
    steady state of its own.
    """
    survives = (turn * shot) ** count
    return held * survives + (1 - shot) * (1 - survives) / (1 - turn * shot)


def _shared_or_two(value: torch.Tensor) -> torch.Tensor:
    """Return one value per block, sharing a single one between the two."""
    flat = value.flatten()
    return flat.repeat(2) if flat.numel() == 1 else flat


#: What each of the three free-recovery waits means when it comes out negative.
_COMPLAINTS = (
    "TI[0] must not precede the first MP2RAGE excitation",
    "TI[1] must leave room for both blocks' readouts between the inversion times",
    "TRinv must leave room for the second block's readouts",
)
