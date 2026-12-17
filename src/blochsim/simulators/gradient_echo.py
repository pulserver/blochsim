"""Multi-gradient-echo water and fat, optionally inversion-recovered, in closed form."""

from __future__ import annotations

__all__ = ["MultiGradientEchoSimulator"]

from collections.abc import Mapping
from typing import Any

import numpy.typing as npt
import torch

from .._model import Simulator

#: The proton gyromagnetic ratio over 2 pi, in Hz/T.
GAMMA_BAR_HZ_PER_T = 42.57747892e6

#: Multi-peak fat spectra: chemical shift from water in ppm, and relative
#: amplitude, one row per peak.
FAT_SPECTRA: dict[str, tuple[tuple[float, float], ...]] = {
    # Middleton, M. S., Hamilton, G., Bydder, M., Sirlin, C. B., "How much fat
    # is under the water peak in liver fat MR spectroscopy?", Proc. ISMRM 17
    # (2009), p. 4331.
    "middleton2009": (
        (-3.80, 0.087),
        (-3.40, 0.693),
        (-2.60, 0.128),
        (-1.94, 0.004),
        (-0.39, 0.039),
        (+0.60, 0.048),
    ),
    # Hamilton, G., Yokoo, T., Bydder, M., et al., "In vivo characterization of
    # the liver fat 1H MR spectrum", NMR in Biomedicine 24.7 (2011),
    # pp. 784-790. https://doi.org/10.1002/nbm.1622
    "hamilton2011": (
        (-3.80, 0.086),
        (-3.40, 0.537),
        (-2.60, 0.165),
        (-1.94, 0.046),
        (-0.39, 0.052),
        (+0.60, 0.114),
    ),
}


def fat_modulation(
    TE: torch.Tensor,  # noqa: N803
    field_strength: float | torch.Tensor,
    spectrum: str,
) -> torch.Tensor:
    """Return the complex fat signal at each echo time, relative to water.

    Parameters
    ----------
    TE : torch.Tensor
        Echo times in ms.
    field_strength : float or torch.Tensor
        Main field in T.
    spectrum : str
        A key of ``FAT_SPECTRA``.

    Returns
    -------
    torch.Tensor
        ``sum_p a_p exp(i 2 pi gamma_bar B0 delta_p TE)``, complex, shaped as
        ``TE``.

    Raises
    ------
    ValueError
        If ``spectrum`` is not a key of ``FAT_SPECTRA``.
    """
    if spectrum not in FAT_SPECTRA:
        raise ValueError(
            f"fat spectrum {spectrum!r} is not one of {sorted(FAT_SPECTRA)}"
        )
    echo_s = TE * 1e-3
    total = torch.zeros((), dtype=torch.complex64, device=echo_s.device)
    for shift_ppm, amplitude in FAT_SPECTRA[spectrum]:
        shift_hz = GAMMA_BAR_HZ_PER_T * field_strength * shift_ppm * 1e-6
        total = total + amplitude * torch.exp(1j * 2 * torch.pi * shift_hz * echo_s)
    return total


def _water_and_fat(
    held: Mapping[str, Any],
    water: Any,
    fat: Any,
    TE: torch.Tensor,  # noqa: N803
    field_strength: float | torch.Tensor,
    fat_spectrum: str,
) -> torch.Tensor:
    """Water and fat longitudinal terms, read out at the echo times."""
    echo_s = TE * 1e-3
    fraction = held.get("fat_fraction", 0.0)
    phase = torch.pi / 180.0 * torch.as_tensor(held.get("fat_phase", 0.0))
    water_decay = torch.exp(-1e3 / held["T2star"] * echo_s) if "T2star" in held else 1.0
    if "fat_T2star" in held:
        fat_decay = torch.exp(-1e3 / held["fat_T2star"] * echo_s)
    else:
        fat_decay = water_decay
    fat_signal = torch.exp(1j * phase) * fat_modulation(
        TE, field_strength, fat_spectrum
    )
    # The off-resonance map follows the Freeman-Hill convention and this
    # expression the Ernst-Anderson one, which turn the opposite way; the fat
    # spectrum's shifts are chemical shifts and turn with the positive sign.
    turn = torch.exp(-1j * 2 * torch.pi * held.get("B0", 0.0) * echo_s)
    signal = (
        1 - fraction
    ) * water * water_decay + fraction * fat * fat_signal * fat_decay
    return held.get("M0", 1.0) * signal * turn


class MultiGradientEchoSimulator(Simulator):
    """Analytic water–fat signal model with optional inversion recovery.

    The fat signal is a weighted sum of spectral peaks at fixed chemical shifts
    [1]_. Water and fat contribute fractions ``1 - fat_fraction`` and
    ``fat_fraction`` of a common complex amplitude, with an additional
    relative phase for fat (``fat_phase``). Both experience voxel off-resonance
    and exponential transverse decay. Water has no decay if ``T2star`` is
    omitted; fat uses the water T2* unless specified separately.

    With an inversion time TI, the water and fat amplitudes are weighted by
    their respective inversion-recovery factors
    ``1 - (1 + inv_efficiency) exp(-TI / T1)``. T1 is required when TI is
    specified; relaxation and inversion-efficiency properties for recovery
    are rejected when TI is omitted. TI equal to zero models the immediate
    post-inversion signal; TI equal to None models no inversion. TI and TE
    are paired entry by entry, so use flattened grids for multiple echo times
    per inversion time. The result is one complex sample per contrast.

    Parameters
    ----------
    TE : float or array-like
        Echo times, in ms.
    TI : float or array-like, default=None
        Inversion times, in ms; ``None`` plays no inversion, unlike ``0``.
    field_strength : float or array-like, default=3.0
        Main field, in T; sets the fat peak frequencies.
    fat_spectrum : str, default="hamilton2011"
        Fat spectrum, a key of ``FAT_SPECTRA``.

    Other Parameters
    ----------------
    T2star : float or array-like, default=None
        Transverse relaxation time of water, in ms; no decay when not given.
    fat_T2star : float or array-like, default=None
        Transverse relaxation time of fat, in ms; ``T2star`` when not given.
    M0 : float or array-like, default=1.0
        Complex scale of water plus fat.
    B0 : float or array-like, default=0.0
        Off-resonance, in Hz.
    fat_fraction : float or array-like, default=0.0
        Fat as a fraction of the signal at zero echo time.
    fat_phase : float or array-like, default=0.0
        Phase of fat relative to water, in degrees.
    T1 : float or array-like
        Longitudinal relaxation time of water, in ms; required with ``TI`` only.
    fat_T1 : float or array-like, default=None
        Longitudinal relaxation time of fat, in ms; ``T1`` when not given.
    inv_efficiency : float or array-like, default=1.0
        Fraction of a perfect inversion.
    fat_inv_efficiency : float or array-like, default=None
        Inversion efficiency of fat; ``inv_efficiency`` when not given.

    Raises
    ------
    ValueError
        At a call with ``TI`` and no ``T1``, or without ``TI`` and any of
        ``T1``, ``fat_T1``, ``inv_efficiency``, ``fat_inv_efficiency``.

    References
    ----------
    .. [1] Hamilton, G., Yokoo, T., Bydder, M., et al., "In vivo
       characterization of the liver fat 1H MR spectrum", NMR in Biomedicine
       24.7 (2011), pp. 784-790. https://doi.org/10.1002/nbm.1622

    Examples
    --------
    .. exec::

        import torch
        from blochsim.simulators import MultiGradientEchoSimulator

        sequence = MultiGradientEchoSimulator(TE=(1.2, 2.4, 3.6, 4.8, 6.0, 7.2))
        signal = sequence.simulate(fat_fraction=(0.0, 0.2), T2star=30.0, B0=15.0)
        print(signal.shape)

        TI, TE = torch.meshgrid(
            torch.tensor([20.0, 200.0, 800.0, 2000.0]),
            torch.tensor([1.2, 2.4, 3.6]),
            indexing="ij",
        )
        recovered = MultiGradientEchoSimulator(TI=TI.flatten(), TE=TE.flatten())
        signal = recovered.simulate(T1=900.0, fat_T1=300.0, fat_fraction=0.2)
        print(signal.shape)

    """

    properties = {
        "T1": None,
        "T2star": None,
        "M0": None,
        "B0": None,
        "inv_efficiency": None,
        "fat_fraction": None,
        "fat_phase": None,
        "fat_T1": None,
        "fat_T2star": None,
        "fat_inv_efficiency": None,
    }

    def evaluate(self, properties: Mapping[str, Any], **sequence: Any) -> torch.Tensor:
        """Return the closed-form signal."""
        return self._signal(properties, **self.tensors(**self.played(**sequence)))

    def _signal(
        self,
        properties: Mapping[str, Any],
        *,
        TE: float | npt.ArrayLike,
        TI: float | npt.ArrayLike | None = None,
        field_strength: float | npt.ArrayLike = 3.0,
        fat_spectrum: str = "hamilton2011",
    ) -> torch.Tensor:
        """Return the transverse magnetization at each echo, or inversion and echo, time."""
        if TI is None:
            recovery = sorted(set(properties) & set(_RECOVERY))
            if recovery:
                raise ValueError(
                    f"{recovery} take effect only with an inversion time TI"
                )
            held = self.with_contrast_axis(properties, TE)
            return _water_and_fat(held, 1.0, 1.0, TE, field_strength, fat_spectrum)
        if "T1" not in properties:
            raise ValueError("an inversion time TI needs the tissue's T1")
        held = self.with_contrast_axis(properties, TI, TE)
        inversion_s = TI * 1e-3
        water_rate = 1e3 / held["T1"]
        fat_rate = 1e3 / held["fat_T1"] if "fat_T1" in held else water_rate
        efficiency = held.get("inv_efficiency", 1.0)
        fat_efficiency = held.get("fat_inv_efficiency", efficiency)
        water = 1 - (1 + efficiency) * torch.exp(-water_rate * inversion_s)
        fat = 1 - (1 + fat_efficiency) * torch.exp(-fat_rate * inversion_s)
        return _water_and_fat(held, water, fat, TE, field_strength, fat_spectrum)


#: Tissue properties only an inversion gives a meaning to.
_RECOVERY = ("T1", "fat_T1", "inv_efficiency", "fat_inv_efficiency")
