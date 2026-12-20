# Simulation

```{eval-rst}
.. currentmodule:: blochsim.simulators
```

Use a named function for one simulation. Supply the same protocol and tissue values documented by its corresponding model, and optionally `diff` for a tissue Jacobian. For repeated evaluations, construct the model once and call it.

```python
from blochsim.models import FSEModel
from blochsim.simulators import fse_sim

values = dict(T1=1000.0, T2=80.0)
protocol = dict(flip=[150.0] * 8, ESP=5.0, TR=3000.0)
signal = fse_sim(**protocol, **values)
model = FSEModel(**protocol)
signal, jacobian = model.jacobian("T2", **values)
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
| {obj}`~blochsim.simulators.mpnrage_sim` | MPRAGE sampled at all shots. |
