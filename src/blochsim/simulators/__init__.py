"""One-shot simulation of the shipped MR signal models.

Each named function constructs and evaluates its model. See the corresponding class in :mod:`blochsim.models`
for the protocol, tissue properties and numerical settings.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from .. import models
from .._model import SignalModel

__all__ = [
    "asl_sim",
    "bssfp_sim",
    "bssfp_train_sim",
    "cest_sim",
    "diffusion_sim",
    "double_angle_sim",
    "fmssfp_sim",
    "fse_sim",
    "hsfp_sim",
    "hyperecho_sim",
    "inversion_recovery_sim",
    "irbssfp_sim",
    "look_locker_sim",
    "lorentzian_sim",
    "molli_sim",
    "mp2rage_sim",
    "mp2rage_train_sim",
    "mprage_sim",
    "mrf_sim",
    "multi_echo_sim",
    "multi_gradient_echo_sim",
    "spgr_sim",
    "spgr_train_sim",
    "spin_echo_sim",
    "stimulated_echo_sim",
    "mpnrage_sim",
]


# These settings configure the model itself rather than an individual call.
_CONSTRUCTOR = frozenset(
    (
        "properties",
        "handlers",
        "tissue_defaults",
        "rf_definitions",
        "pulse",
        "shims",
        "resolve",
        "crusher_dephasing_rad",
        "voxel_size_m",
        "slice_position_m",
        "pools",
    )
)


def _simulate(
    model: type[SignalModel], diff: Any, values: dict[str, Any]
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    held = {
        name: values.pop(name)
        for name in tuple(values)
        if name in _CONSTRUCTOR and values[name] is not None
    }
    acquisition = model(**held)
    given = {name: value for name, value in values.items() if value is not None}
    if diff is None:
        return acquisition(**given)
    return acquisition.jacobian(diff, **given)


def asl_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.ASLModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.ASLModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.ASLModel` for acquisition and tissue values.
    """
    return _simulate(models.ASLModel, diff, values)


def bssfp_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.bSSFPModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.bSSFPModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.bSSFPModel` for acquisition and tissue values.
    """
    return _simulate(models.bSSFPModel, diff, values)


def bssfp_train_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.bSSFPTrainModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.bSSFPTrainModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.bSSFPTrainModel` for acquisition and tissue values.
    """
    return _simulate(models.bSSFPTrainModel, diff, values)


def cest_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.CESTModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.CESTModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.CESTModel` for acquisition and tissue values.
    """
    return _simulate(models.CESTModel, diff, values)


def diffusion_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.DiffusionModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.DiffusionModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.DiffusionModel` for acquisition and tissue values.
    """
    return _simulate(models.DiffusionModel, diff, values)


def double_angle_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.DoubleAngleModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.DoubleAngleModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.DoubleAngleModel` for acquisition and tissue values.
    """
    return _simulate(models.DoubleAngleModel, diff, values)


def fmssfp_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.fmSSFPModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.fmSSFPModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.fmSSFPModel` for acquisition and tissue values.
    """
    return _simulate(models.fmSSFPModel, diff, values)


def fse_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.FSEModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.FSEModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.FSEModel` for acquisition and tissue values.
    """
    return _simulate(models.FSEModel, diff, values)


def hsfp_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.HSFPModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.HSFPModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.HSFPModel` for acquisition and tissue values.
    """
    return _simulate(models.HSFPModel, diff, values)


def hyperecho_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.HyperechoModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.HyperechoModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.HyperechoModel` for acquisition and tissue values.
    """
    return _simulate(models.HyperechoModel, diff, values)


def inversion_recovery_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.InversionRecoveryModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.InversionRecoveryModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.InversionRecoveryModel` for acquisition and tissue values.
    """
    return _simulate(models.InversionRecoveryModel, diff, values)


def irbssfp_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.IRbSSFPModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.IRbSSFPModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.IRbSSFPModel` for acquisition and tissue values.
    """
    return _simulate(models.IRbSSFPModel, diff, values)


def look_locker_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.LookLockerModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.LookLockerModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.LookLockerModel` for acquisition and tissue values.
    """
    return _simulate(models.LookLockerModel, diff, values)


def lorentzian_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.LorentzianModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.LorentzianModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.LorentzianModel` for acquisition and tissue values.
    """
    return _simulate(models.LorentzianModel, diff, values)


def molli_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.MOLLIModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.MOLLIModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.MOLLIModel` for acquisition and tissue values.
    """
    return _simulate(models.MOLLIModel, diff, values)


def mp2rage_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.MP2RAGEModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.MP2RAGEModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.MP2RAGEModel` for acquisition and tissue values.
    """
    return _simulate(models.MP2RAGEModel, diff, values)


def mp2rage_train_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.MP2RAGETrainModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.MP2RAGETrainModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.MP2RAGETrainModel` for acquisition and tissue values.
    """
    return _simulate(models.MP2RAGETrainModel, diff, values)


def mprage_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.MPRAGEModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.MPRAGEModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.MPRAGEModel` for acquisition and tissue values.
    """
    return _simulate(models.MPRAGEModel, diff, values)


def mrf_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.MRFModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.MRFModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.MRFModel` for acquisition and tissue values.
    """
    return _simulate(models.MRFModel, diff, values)


def multi_echo_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.MultiEchoModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.MultiEchoModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.MultiEchoModel` for acquisition and tissue values.
    """
    return _simulate(models.MultiEchoModel, diff, values)


def multi_gradient_echo_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.MultiGradientEchoModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.MultiGradientEchoModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.MultiGradientEchoModel` for acquisition and tissue values.
    """
    return _simulate(models.MultiGradientEchoModel, diff, values)


def spgr_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.SPGRModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.SPGRModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.SPGRModel` for acquisition and tissue values.
    """
    return _simulate(models.SPGRModel, diff, values)


def spgr_train_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.SPGRTrainModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.SPGRTrainModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.SPGRTrainModel` for acquisition and tissue values.
    """
    return _simulate(models.SPGRTrainModel, diff, values)


def spin_echo_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.SpinEchoModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.SpinEchoModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.SpinEchoModel` for acquisition and tissue values.
    """
    return _simulate(models.SpinEchoModel, diff, values)


def stimulated_echo_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate :class:`~blochsim.models.StimulatedEchoModel`.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Protocol, tissue and settings of :class:`~blochsim.models.StimulatedEchoModel`.

    Returns
    -------
    signal : array-like
        Simulated signal in the input array library.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    See :class:`~blochsim.models.StimulatedEchoModel` for acquisition and tissue values.
    """
    return _simulate(models.StimulatedEchoModel, diff, values)


def mpnrage_sim(
    *, diff: str | Sequence[str] | None = None, **values: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate an MPnRAGE train sampled at every excitation.

    Parameters
    ----------
    diff : str or sequence of str, default=None
        Tissue properties to differentiate.
    **values
        Arguments of :class:`~blochsim.models.MPRAGEModel`; TI defaults to zero.

    Returns
    -------
    signal : array-like
        Simulated signal over the train.
    jacobian : array-like
        Returned if diff is specified.

    Examples
    --------
    >>> from blochsim.simulators import mpnrage_sim
    >>> signal = mpnrage_sim(nshots=100, flip=5.0, TR=10.0, T1=1000.0)
    """
    return mprage_sim(
        diff=diff, **{"TI": 0.0, "reference": 0, "sampled": "all", **values}
    )
