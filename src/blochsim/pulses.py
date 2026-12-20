"""RF waveform resources, slice integration and local RF rotations."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch

from .sequence._description import RfDefinition, ShimDefinition, rf_definition
from .sequence._transition import SliceProfile, compose_spinor

__all__ = ["RFWaveform", "ShimDefinition", "SliceProfile", "SpinorRotation"]


class RFWaveform:
    """Normalized sampled RF envelope for a signal model.

    Parameters
    ----------
    waveform : array-like
        Complex envelope of shape (samples,) or (channels, samples).
    dwell_s : float
        Duration of a sample in seconds.
    bandwidth_hz : float, default=0.0
        RF bandwidth in Hz. Zero denotes a nonselective pulse.
    definition_id : int, default=0
        Identifier referenced by operators.
    band_frequency_offsets_hz : sequence of float, default=None
        Centres of the simultaneously excited bands.
    band_bandwidth_hz : float, default=None
        Bandwidth of one band in Hz.
    rf_raster_time_s : float, default=1e-6
        Reference raster in seconds.

    Examples
    --------
    >>> waveform = RFWaveform(torch.ones(10), dwell_s=1e-5)
    >>> waveform.channel_count
    1

    Attributes
    ----------
    id : int
        RF waveform identifier.
    bandwidth_hz : float
        Pulse bandwidth.
    channel_count : int
        Number of RF transmit channels.
    """

    def __init__(
        self,
        waveform: Any,
        *,
        dwell_s: float,
        bandwidth_hz: float = 0.0,
        definition_id: int = 0,
        band_frequency_offsets_hz: Any = None,
        band_bandwidth_hz: float | None = None,
        rf_raster_time_s: float = 1e-6,
    ):
        self._definition = rf_definition(
            waveform,
            dwell_s=dwell_s,
            bandwidth_hz=bandwidth_hz,
            definition_id=definition_id,
            band_frequency_offsets_hz=band_frequency_offsets_hz,
            band_bandwidth_hz=band_bandwidth_hz,
            rf_raster_time_s=rf_raster_time_s,
        )

    @property
    def id(self) -> int:
        """Identifier of the waveform."""
        return self._definition.id

    @property
    def bandwidth_hz(self) -> float:
        """RF bandwidth in Hz."""
        return self._definition.bandwidth_hz

    @property
    def channel_count(self) -> int:
        """Number of transmit channels."""
        return self._definition.channel_count

    def _as_definition(self) -> RfDefinition:
        return self._definition


class SpinorRotation:
    """Cayley-Klein rotation of a sampled RF drive.

    Parameters
    ----------
    drive : torch.Tensor or iterable of torch.Tensor
        Complex transverse turn in radians per sample, with the sample axis first.
    """

    def __init__(self, drive: Any):
        self._drive = drive if isinstance(drive, torch.Tensor) else tuple(drive)

    def __call__(
        self, turn_z: torch.Tensor | Iterable[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate the rotation for longitudinal turns in radians per sample.

        Parameters
        ----------
        turn_z : torch.Tensor or iterable of torch.Tensor
            Longitudinal turn for each spin, shared by samples or specified
            separately for each sample.

        Returns
        -------
        a, b : torch.Tensor
            Complex Cayley-Klein pair. For a spin starting on +z, transverse
            and longitudinal magnetization are ``-2 conj(a b)`` and ``|a|² - |b|²``.
        """
        return compose_spinor(self._drive, turn_z)
