# Simulators

```{eval-rst}
.. currentmodule:: blochsim
```

Built-in subclasses of {class}`~blochsim.Simulator`. Supply the protocol and tissue parameters to the constructor or to {meth}`~blochsim.Simulator.simulate`; call-time values override constructor defaults. {func}`~blochsim.simulate` also evaluates the signal and optionally its tissue Jacobian. See {doc}`../explanations/signal-model`.

## Closed form

Signal models evaluated using analytical expressions.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.simulators.bSSFPSimulator` | Balanced steady-state free precession (bSSFP) signal at the echo time. |
| {obj}`~blochsim.simulators.SPGRSimulator` | Spoiled gradient echo (SPGR, FLASH) steady state, in closed form. |
| {obj}`~blochsim.simulators.MP2RAGESimulator` | MP2RAGE: an inversion followed by two spoiled gradient-echo blocks. |
| {obj}`~blochsim.simulators.InversionRecoverySimulator` | Inversion-recovery T1 relaxometry, in closed form. |
| {obj}`~blochsim.simulators.MultiEchoSimulator` | Multi-echo T2 relaxometry, in closed form. |
| {obj}`~blochsim.simulators.DoubleAngleSimulator` | Double-angle B1 mapping, in closed form. |
| {obj}`~blochsim.simulators.SpinEchoSimulator` | Spin echo with partial longitudinal recovery, in closed form. |
| {obj}`~blochsim.simulators.LookLockerSimulator` | Look-Locker inversion recovery under a spoiled train of small flip angles. |
| {obj}`~blochsim.simulators.MOLLISimulator` | Modified Look-Locker inversion recovery (MOLLI): readout blocks separated by free recovery. |
| {obj}`~blochsim.simulators.IRbSSFPSimulator` | Inversion-recovery balanced SSFP (IR-TrueFISP) signal, in closed form. |
| {obj}`~blochsim.simulators.HSFPSimulator` | Hybrid-state free precession (HSFP) of a balanced train, in closed form. |
| {obj}`~blochsim.simulators.MultiGradientEchoSimulator` | Multi-gradient-echo signal of water and fat, in closed form. |
| {obj}`~blochsim.simulators.IRMultiGradientEchoSimulator` | Inversion-recovery multi-gradient-echo signal of water and fat, in closed form. |
| {obj}`~blochsim.simulators.DiffusionSimulator` | Diffusion-weighted signal attenuation by Gaussian diffusion, in closed form. |
| {obj}`~blochsim.simulators.LorentzianSimulator` | Z-spectrum (CEST) as equilibrium minus one Lorentzian line per pool. |
| {obj}`~blochsim.simulators.ASLSimulator` | Arterial spin labelling (ASL) control-label difference signal, in closed form. |

## State machine

Sequence models evaluated event by event with the extended phase graph engine ({doc}`../explanations/epg`).

| Object | Description |
| --- | --- |
| {obj}`~blochsim.simulators.FSESimulator` | Fast (turbo) spin echo (FSE, RARE) train, sampled at every echo. |
| {obj}`~blochsim.simulators.HyperechoSimulator` | Hyperecho train: refocusing pulses mirrored about a central pulse. |
| {obj}`~blochsim.simulators.StimulatedEchoSimulator` | Stimulated-echo sequence: three pulses, sampled at the spin echo and the stimulated echo. |
| {obj}`~blochsim.simulators.MPRAGESimulator` | MPRAGE: inversion-prepared spoiled GRE, sampled at the specified centre shot. |
| {obj}`~blochsim.simulators.MPnRAGESimulator` | MPnRAGE: inversion-prepared spoiled GRE, sampled at every excitation. |
| {obj}`~blochsim.simulators.MRFSimulator` | MR fingerprinting with an unbalanced SSFP (FISP) train. |
| {obj}`~blochsim.simulators.FLASHSimulator` | Spoiled gradient-echo (FLASH, SPGR) train from equilibrium, optionally inverted first. |
| {obj}`~blochsim.simulators.TrueFISPSimulator` | Balanced SSFP (TrueFISP, FIESTA) train from equilibrium, optionally inverted first. |
| {obj}`~blochsim.simulators.fmSSFPSimulator` | Frequency-modulated balanced SSFP (fmSSFP) train. |
| {obj}`~blochsim.simulators.CESTSimulator` | Chemical exchange saturation transfer (CEST) Z-spectrum by Bloch-McConnell simulation. |
