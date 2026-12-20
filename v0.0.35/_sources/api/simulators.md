# Signal model catalogue

```{eval-rst}
.. currentmodule:: blochsim
```

A model describes an acquisition and can be evaluated directly or supplied to a simulator, estimator, reconstruction adapter or design objective. These models are available from `blochsim.models`.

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
| {obj}`~blochsim.models.MPRAGEModel` | Inversion-prepared spoiled GRE: MPRAGE at the reference shot, or MPnRAGE at every excitation. |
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
