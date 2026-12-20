"""The sequences that ship with BlochSim, as :class:`~blochsim.SignalModel` subclasses.

Each is a pulse sequence named as in the literature: gradient-echo, spin-echo and
balanced SSFP trains, inversion-prepared (MPRAGE and MPnRAGE, MP2RAGE, Look-Locker)
and fingerprinting sequences, and the closed-form relaxometry contrasts. The
sequence's protocol (flip angles, timings, counts) is given to the constructor
and tissue properties to :meth:`~blochsim.SignalModel.__call__`; each class
documents both. Closed-form classes evaluate their expression directly, the
others play their event train through the state machine.
"""

from __future__ import annotations

__all__ = [
    "ASLModel",
    "CESTModel",
    "DiffusionModel",
    "DoubleAngleModel",
    "SPGRTrainModel",
    "FSEModel",
    "HSFPModel",
    "HyperechoModel",
    "IRbSSFPModel",
    "InversionRecoveryModel",
    "LookLockerModel",
    "LorentzianModel",
    "MOLLIModel",
    "MP2RAGEModel",
    "MP2RAGETrainModel",
    "MPRAGEModel",
    "MPNRAGEModel",
    "MRFModel",
    "MultiEchoModel",
    "MultiGradientEchoModel",
    "SPGRModel",
    "SpinEchoModel",
    "StimulatedEchoModel",
    "bSSFPTrainModel",
    "bSSFPModel",
    "fmSSFPModel",
]

from .asl import ASLModel
from .bssfp import bSSFPModel
from .bssfp_train import bSSFPTrainModel
from .cest import CESTModel, LorentzianModel
from .diffusion import DiffusionModel
from .fmssfp import fmSSFPModel
from .fse import FSEModel, HyperechoModel
from .gradient_echo import MultiGradientEchoModel
from .hsfp import HSFPModel
from .looklocker import IRbSSFPModel, LookLockerModel, MOLLIModel
from .mp2rage import MP2RAGEModel, MP2RAGETrainModel
from .mprage import MPNRAGEModel, MPRAGEModel
from .mrf import MRFModel
from .relaxometry import (
    DoubleAngleModel,
    InversionRecoveryModel,
    MultiEchoModel,
)
from .spgr import SPGRModel
from .spgr_train import SPGRTrainModel
from .spin_echo import SpinEchoModel
from .stimulated_echo import StimulatedEchoModel
