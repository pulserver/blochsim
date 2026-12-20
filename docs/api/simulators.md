# Signal model catalogue

```{eval-rst}
.. currentmodule:: blochsim
```

A model describes an acquisition and can be evaluated directly or supplied to a simulator, estimator, reconstruction adapter or design objective. These models are available from `blochsim.models`.

All catalogue models use the call interface documented on {class}`~blochsim.SignalModel`. EPG model construction and import methods are described on {class}`~blochsim.EPGModel`; closed-form models have no event layout.

## Spoiled and multi-echo gradient echo

| Model | Description |
| --- | --- |
| {obj}`~blochsim.models.SPGRModel` | Spoiled gradient echo (SPGR) steady state, in closed form. |
| {obj}`~blochsim.models.SPGRTrainModel` | Spoiled gradient-echo (SPGR) train from equilibrium, optionally inverted first. |
| {obj}`~blochsim.models.MultiGradientEchoModel` | Multi-gradient-echo signal of water and fat, optionally inversion-recovered, in closed form. |

## Balanced and hybrid-state SSFP

| Model | Description |
| --- | --- |
| {obj}`~blochsim.models.bSSFPModel` | Balanced steady-state free precession (bSSFP) signal at the echo time. |
| {obj}`~blochsim.models.bSSFPTrainModel` | Balanced SSFP train from equilibrium, optionally inverted first. |
| {obj}`~blochsim.models.fmSSFPModel` | Frequency-modulated balanced SSFP (fmSSFP) train. |
| {obj}`~blochsim.models.HSFPModel` | Hybrid-state free precession (HSFP) of a balanced train, in closed form. |
| {obj}`~blochsim.models.IRbSSFPModel` | Inversion-recovery balanced SSFP (IR-bSSFP) signal, in closed form. |

## Spin echo and refocusing

| Model | Description |
| --- | --- |
| {obj}`~blochsim.models.SpinEchoModel` | Spin echo with partial longitudinal recovery, in closed form. |
| {obj}`~blochsim.models.MultiEchoModel` | Multi-echo T2 relaxometry, in closed form. |
| {obj}`~blochsim.models.FSEModel` | Fast (turbo) spin echo (FSE, RARE) train, sampled at every echo. |
| {obj}`~blochsim.models.HyperechoModel` | Hyperecho train: refocusing pulses mirrored about a central pulse. |
| {obj}`~blochsim.models.StimulatedEchoModel` | Stimulated-echo sequence: three pulses, sampled at the spin echo and the stimulated echo. |

## Inversion recovery and relaxometry

| Model | Description |
| --- | --- |
| {obj}`~blochsim.models.MPRAGEModel` | Inversion-prepared spoiled GRE sampled at the reference shot. |
| {obj}`~blochsim.models.MPNRAGEModel` | Inversion recovery curve sampled at every excitation. |
| {obj}`~blochsim.models.MP2RAGEModel` | MP2RAGE: closed-form steady-state reference samples. |
| {obj}`~blochsim.models.MP2RAGETrainModel` | MP2RAGE: event-based simulation of the inversion/readout train. |
| {obj}`~blochsim.models.InversionRecoveryModel` | Inversion-recovery T1 relaxometry, in closed form. |
| {obj}`~blochsim.models.LookLockerModel` | Look-Locker inversion recovery under a spoiled train of small flip angles. |
| {obj}`~blochsim.models.MOLLIModel` | Modified Look-Locker inversion recovery (MOLLI): readout blocks separated by free recovery. |

## B1 mapping

| Model | Description |
| --- | --- |
| {obj}`~blochsim.models.DoubleAngleModel` | Double-angle B1 mapping, in closed form. |

## Fingerprinting

| Model | Description |
| --- | --- |
| {obj}`~blochsim.models.MRFModel` | MR fingerprinting with an unbalanced SSFP (FISP) train. |

## Other tissue contrast models

| Model | Description |
| --- | --- |
| {obj}`~blochsim.models.ASLModel` | Arterial spin labelling (ASL) control-label difference signal, in closed form. |
| {obj}`~blochsim.models.DiffusionModel` | Diffusion-weighted signal attenuation by Gaussian diffusion, in closed form. |
| {obj}`~blochsim.models.CESTModel` | Chemical exchange saturation transfer (CEST) Z-spectrum by Bloch-McConnell simulation. |
| {obj}`~blochsim.models.LorentzianModel` | Z-spectrum (CEST) as equilibrium minus one Lorentzian line per pool. |

## One-shot simulation functions

Use a named function for one simulation. Supply the same protocol and tissue values documented by its corresponding model, and optionally `diff` for a tissue Jacobian. For repeated evaluations, construct the model once and call it.

```python
from blochsim.models import FSEModel
from blochsim.simulators import fse_sim

values = dict(T1=1000.0, T2=80.0)
protocol = dict(flip=[150.0] * 8, ESP=5.0, TR=3000.0)
signal = fse_sim(**protocol, **values)
model = FSEModel(**protocol)
signal, jacobian = model(diff="T2", **values)
```

| Function | Model |
| --- | --- |
| {obj}`~blochsim.simulators.asl_sim` | {class}`~blochsim.models.ASLModel` |
| {obj}`~blochsim.simulators.bssfp_sim` | {class}`~blochsim.models.bSSFPModel` |
| {obj}`~blochsim.simulators.bssfp_train_sim` | {class}`~blochsim.models.bSSFPTrainModel` |
| {obj}`~blochsim.simulators.cest_sim` | {class}`~blochsim.models.CESTModel` |
| {obj}`~blochsim.simulators.diffusion_sim` | {class}`~blochsim.models.DiffusionModel` |
| {obj}`~blochsim.simulators.double_angle_sim` | {class}`~blochsim.models.DoubleAngleModel` |
| {obj}`~blochsim.simulators.fmssfp_sim` | {class}`~blochsim.models.fmSSFPModel` |
| {obj}`~blochsim.simulators.fse_sim` | {class}`~blochsim.models.FSEModel` |
| {obj}`~blochsim.simulators.hsfp_sim` | {class}`~blochsim.models.HSFPModel` |
| {obj}`~blochsim.simulators.hyperecho_sim` | {class}`~blochsim.models.HyperechoModel` |
| {obj}`~blochsim.simulators.inversion_recovery_sim` | {class}`~blochsim.models.InversionRecoveryModel` |
| {obj}`~blochsim.simulators.irbssfp_sim` | {class}`~blochsim.models.IRbSSFPModel` |
| {obj}`~blochsim.simulators.look_locker_sim` | {class}`~blochsim.models.LookLockerModel` |
| {obj}`~blochsim.simulators.lorentzian_sim` | {class}`~blochsim.models.LorentzianModel` |
| {obj}`~blochsim.simulators.molli_sim` | {class}`~blochsim.models.MOLLIModel` |
| {obj}`~blochsim.simulators.mp2rage_sim` | {class}`~blochsim.models.MP2RAGEModel` |
| {obj}`~blochsim.simulators.mp2rage_train_sim` | {class}`~blochsim.models.MP2RAGETrainModel` |
| {obj}`~blochsim.simulators.mprage_sim` | {class}`~blochsim.models.MPRAGEModel` |
| {obj}`~blochsim.simulators.mrf_sim` | {class}`~blochsim.models.MRFModel` |
| {obj}`~blochsim.simulators.multi_echo_sim` | {class}`~blochsim.models.MultiEchoModel` |
| {obj}`~blochsim.simulators.multi_gradient_echo_sim` | {class}`~blochsim.models.MultiGradientEchoModel` |
| {obj}`~blochsim.simulators.spgr_sim` | {class}`~blochsim.models.SPGRModel` |
| {obj}`~blochsim.simulators.spgr_train_sim` | {class}`~blochsim.models.SPGRTrainModel` |
| {obj}`~blochsim.simulators.spin_echo_sim` | {class}`~blochsim.models.SpinEchoModel` |
| {obj}`~blochsim.simulators.stimulated_echo_sim` | {class}`~blochsim.models.StimulatedEchoModel` |
| {obj}`~blochsim.simulators.mpnrage_sim` | {class}`~blochsim.models.MPNRAGEModel` |
