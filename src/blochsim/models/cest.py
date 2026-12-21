"""The Z-spectrum: Lorentzian lines in closed form, and pulsed saturation simulated."""

from __future__ import annotations

__all__ = ["CESTModel", "LorentzianModel"]

from collections.abc import Mapping
from typing import Any

import numpy.typing as npt
import torch

from .._model import ClosedFormModel, EPGModel
from ..operators import OffResonancePulse, SampledRFPulse, SpoilTransverse
from ._pulses import sample_count
from .gradient_echo import GAMMA_BAR_HZ_PER_T


class LorentzianModel(ClosedFormModel):
    """Lorentzian model of a chemical exchange saturation transfer (CEST) Z-spectrum.

    The model represents the water signal as the superposition of Lorentzian
    dips centred at the pool offsets [1]_:

    ``M0 (1 - sum_i A_i (W_i / 2)^2 / ((W_i / 2)^2 + (offset - shift_i)^2))``

    The result is a real water signal with one value per saturation frequency.
    This empirical model does not simulate exchange dynamics; see
    :class:`~blochsim.models.CESTModel` for a Bloch–McConnell model.

    Parameters
    ----------
    pools : int, default=1
        Number of Lorentzian lines; at least 1.
    offsets : array-like
        Saturation offsets from water, in the unit of the pool widths and shifts
        (conventionally ppm). Passed by keyword.
    **values
        Properties or protocol arguments to fix.

    Tissue properties
    -----------------
    M0 : float or array-like, default=1.0
        Water signal off saturation.
    pool1_amplitude, pool2_amplitude, ... : float or array-like
        Depth of each line, as a fraction of ``M0``. There is one of each
        property below per pool, numbered from one.
    pool1_width, pool2_width, ... : float or array-like
        Full width at half maximum of each line, in the unit of ``offsets``.
    pool1_shift, pool2_shift, ... : float or array-like
        Centre of each line, in the unit of ``offsets``.

    References
    ----------
    .. [1] Zaiss, M., Schmitt, B., Bachert, P., "Quantitative separation of
       CEST effect from magnetization transfer and spillover effects by
       Lorentzian-line-fit analysis of z-spectra", Journal of Magnetic
       Resonance 211.2 (2011), pp. 149-155.
       https://doi.org/10.1016/j.jmr.2011.05.001

    Examples
    --------
    .. exec::

        import torch
        from blochsim.models import LorentzianModel

        sequence = LorentzianModel(2, offsets=torch.linspace(-5.0, 5.0, 41))
        signal = sequence(
            pool1_amplitude=0.9, pool1_width=1.5, pool1_shift=0.0,
            pool2_amplitude=0.1, pool2_width=2.0, pool2_shift=3.5,
        )
        print(signal.shape)
    """

    properties = {"M0": 1.0}
    pools: int = 1

    def __init__(self, pools: int = 1, **values: Any) -> None:
        self.pools = int(pools)
        if self.pools < 1:
            raise ValueError(f"a Z-spectrum needs at least one pool, got {pools}")
        self.properties = {
            "M0": 1.0,
            **{
                f"pool{index}_{what}": None
                for index in range(1, self.pools + 1)
                for what in ("amplitude", "width", "shift")
            },
        }
        super().__init__(**values)

    def _evaluate(
        self,
        properties: Mapping[str, Any],
        *,
        offsets: npt.ArrayLike,
    ) -> torch.Tensor:
        """Return the saturated water signal at each offset."""
        held = self._with_contrast_axis(properties, offsets)
        remaining = 1.0
        for index in range(1, self.pools + 1):
            amplitude = held[f"pool{index}_amplitude"]
            half = held[f"pool{index}_width"] / 2
            distance = offsets - held[f"pool{index}_shift"]
            remaining = remaining - amplitude * half**2 / (half**2 + distance**2)
        return held.get("M0", 1.0) * remaining


class CESTModel(EPGModel):
    """Simulate a CEST Z-spectrum using the Bloch–McConnell equations.

    Each saturation frequency is simulated from equilibrium with a train of
    rectangular pulses, an ideally spoiled recovery delay and a pi/2 readout pulse.
    Free water and the specified exchanging pools (``poolB_*`` to ``poolE_*``)
    evolve throughout the preparation [1]_. RF phase is continuous across the
    pulse train, with phase advanced during the pulses but not during the
    interpulse delays. The real output is the longitudinal magnetization sampled
    at each saturation frequency, with frequency on the trailing axis.

    Parameters
    ----------
    offsets : array-like
        Saturation offsets from the free water, in ppm.
    field_strength : float, default=3.0
        Main field, in T; converts ppm to Hz.
    B1sat : float, default=1.0
        Saturation pulse amplitude, in microtesla.
    npulses : int, default=1
        Saturation pulses per offset.
    pulse_duration : float, default=100.0
        Duration of each pulse, in ms; a whole number of ``dwell``.
    interpulse_delay : float, default=0.0
        Delay between pulses, in ms.
    recovery : float, default=6.5
        Spoiled delay from the last pulse to the read, in ms.
    dwell : float, default=0.01
        Hold time of each pulse sample, in ms.
    states : int, default=1
        Number of retained EPG orders. Only order zero is required for the
        rotating-frame pulses and ideally spoiled recovery delay.

    Tissue properties
    -----------------
    T1, T2 : float or array-like
        Relaxation times of the free water, in ms.
    M0 : float or array-like, default=1.0
        Equilibrium magnetization.
    B1 : float or array-like, default=1.0
        Transmit field, as a fraction of ``B1sat``.
    B0 : float or array-like, default=0.0
        Off-resonance, in Hz.
    poolB_fraction, poolB_exchange, poolB_T1, poolB_T2, poolB_shift : float or array-like
        Exchanging pool: fraction of ``M0``, exchange rate (Hz), T1 and T2 (ms),
        shift from water (Hz). Further pools take ``poolC_*`` to ``poolE_*``.

    Notes
    -----
    Corresponds to the CEST model in BART's ``sim`` command.

    References
    ----------
    .. [1] Zaiss, M., Bachert, P., "Chemical exchange saturation transfer
       (CEST) and MR Z-spectroscopy in vivo: a review of theoretical
       approaches and methods", Physics in Medicine and Biology 58.22 (2013),
       pp. R221-R269. https://doi.org/10.1088/0031-9155/58/22/R221

    Examples
    --------
    .. exec::

        import torch
        from blochsim.models import CESTModel

        sequence = CESTModel(offsets=torch.linspace(-5.0, 5.0, 21))
        spectrum = sequence(
            T1=1300.0, T2=75.0,
            poolB_fraction=0.001, poolB_exchange=1000.0, poolB_T1=1300.0,
            poolB_T2=10.0, poolB_shift=3.5 * 127.7,
        )
        print(spectrum.shape)
    """

    properties = {
        "T1": None,
        "T2": None,
        "M0": 1.0,
        "B1": 1.0,
        "B0": 0.0,
    }
    # The pulses are played in the rotating frame and the delay before the
    # read spoils, so no order but zero ever holds anything.
    states = 1
    _import_requires_handlers = True

    def layout(
        self,
        *,
        offsets: npt.ArrayLike,
        field_strength: float = 3.0,
        B1sat: float = 1.0,
        npulses: int = 1,
        pulse_duration: float = 100.0,
        interpulse_delay: float = 0.0,
        recovery: float = 6.5,
        dwell: float = 0.01,
    ) -> list:
        """Return one saturation train and read per offset.

        Raises
        ------
        ValueError
            If a pulse is not a whole number of samples.
        """
        if self.handlers.saturation is not OffResonancePulse:
            raise ValueError(
                "CESTModel defines sampled saturation pulses; a custom saturation handler cannot also define the waveform"
            )
        dwell_s = 1e-3 * dwell
        count = sample_count(1e-3 * pulse_duration, dwell_s)
        nutation = 2 * torch.pi * GAMMA_BAR_HZ_PER_T * 1e-6 * torch.as_tensor(B1sat)
        waveform = nutation * torch.ones(count, dtype=torch.float64)
        offset_hz = (
            GAMMA_BAR_HZ_PER_T
            * 1e-6
            * field_strength
            * torch.atleast_1d(torch.as_tensor(offsets)).to(torch.float64)
        )
        parts: list = []
        pulse_s = count * dwell_s
        for pulse in range(int(npulses)):
            # Each pulse takes up the phase the one before it ended at.
            carried = -2 * torch.pi * offset_hz * pulse * pulse_s
            parts.append(
                SampledRFPulse(
                    waveform, dwell_s, phase_rad=carried, offset_hz=offset_hz
                )
            )
            if pulse < npulses - 1 and interpulse_delay > 0:
                parts.append(self.handlers.wait(1e-3 * interpulse_delay))
        parts += [
            SpoilTransverse(),
            self.handlers.wait(1e-3 * recovery),
            self.handlers.excitation(torch.pi / 2),
            self.handlers.readout(),
        ]
        return parts

    def _evaluate(self, properties: Mapping[str, Any], **sequence: Any) -> torch.Tensor:
        """Return the longitudinal magnetization, offsets last."""
        # One train per offset, each read once: (offsets, voxels) or, for a
        # single voxel, (offsets,).
        signal = super()._evaluate(properties, **sequence)[..., 0].movedim(0, -1)
        # The read is a pi/2 pulse, which the transmit field scales and turns
        # like every other, so it lays Mz along -i exp(i phase) sin(b1 pi/2).
        tissue = self._tissue(properties)
        b1 = torch.as_tensor(tissue.b1, device=signal.device)
        phase = torch.as_tensor(tissue.b1_phase_rad, device=signal.device)
        read = -1j * torch.sin(b1 * torch.pi / 2) * torch.exp(1j * phase)
        batch = self._batch(properties)
        if batch:
            read = torch.broadcast_to(read, batch).reshape(-1, 1)
        return (signal / read.to(signal.dtype)).real
