# Signal models

```{eval-rst}
.. currentmodule:: blochsim
```

{class}`SignalModel` is the signal-model interface shared by the estimators, reconstruction adapters and sequence optimizer.

An {class}`EPGModel` implements {meth}`EPGModel.layout` using magnetization operators. A {class}`ClosedFormModel` implements {meth}`ClosedFormModel.evaluate` as an analytical expression. Construct a concrete model with its protocol and fixed tissue properties; values passed to the call override them. Call `model.jacobian("T1", "T2", ...)` for the tissue Jacobian. The model also supplies derivatives to application wrappers.

This unbalanced inversion-prepared train illustrates the layout:

```python
import torch

from blochsim import EventHandlers, EPGModel
from blochsim.operators import Excitation, IdealInversion, SampleThenShift


class SSFPMRF(EPGModel):
    properties = {"T1": None, "T2": None}
    handlers = EventHandlers(
        excitation=Excitation, inversion=IdealInversion, readout=SampleThenShift
    )
    states = 10

    def layout(self, *, flip, TR, TI=0.0):
        parts = [self.handlers.inversion(duration_s=TI * 1e-3)]
        for angle in torch.deg2rad(torch.as_tensor(flip)):
            parts += [
                self.handlers.excitation(angle),
                self.handlers.readout(duration_s=TR * 1e-3),
            ]
        return parts


mrf = SSFPMRF(flip=[5.0, 10.0, 20.0], TR=12.0, TI=100.0)
signal = mrf(T1=1000.0, T2=80.0)
```

This simplified example samples immediately after each excitation; the built-in MRF model additionally specifies the echo timing. An analytical model instead computes its signal in `evaluate()` from the tissue properties (see the {doc}`../examples/course` for implementations).

## Model classes

| Object | Description |
| --- | --- |
| {obj}`~blochsim.SignalModel` | Common interface for simulation and derivatives. |
| {obj}`~blochsim.EPGModel` | Event-based signal model with a timed operator layout. |
| {obj}`~blochsim.ClosedFormModel` | Analytical signal model without an event layout. |

## Tissue properties

Model catalogue pages distinguish protocol parameters from the tissue properties supplied when calling the model. The same tissue values can be fixed at construction. EPG models accept native tissue inputs in addition to the properties they declare; closed-form models accept only their declared `properties`. See the table below.


| Tissue input | Meaning |
| --- | --- |
| `T1`, `T2` | Relaxation times in ms. |
| `M0`, `B1`, `B1phase`, `B0` | Equilibrium magnetization, relative transmit amplitude, transmit phase in rad, off-resonance in Hz; defaults 1, 1, 0, 0. |
| `T2prime` | Reversible dephasing time in ms; infinity disables it. |
| `inv_efficiency` | Fraction of ideal inversion; default 1. |
| `D`, `v` | Diffusion coefficient in µm²/ms and velocity in m/s; default zero. |
| `bound_fraction`, `bound_exchange`, `bound_T1`, `bound_T2` | Semisolid pool fraction, exchange in Hz, relaxation in ms; defaults 0, 0, 1000, 0.012. |
| `poolB_fraction`, `poolB_exchange`, `poolB_T1`, `poolB_T2`, `poolB_shift` | Additional water pool (B through E): fraction, exchange rate in Hz, relaxation in ms, chemical shift in Hz. |

Voxel geometry (`voxel_size_m`, `slice_position_m`) may be fixed on the acquisition or supplied with the simulated values when it is needed by diffusion, flow or off-slice saturation. Supply `dephasing_rad` on gradient operators to calibrate the common EPG order.

## Imported acquisitions

Construct a concrete EPG model with `FSEModel.from_pulseq("train.seq")` or read an MRD stream with `header, models = FSEModel.from_mrd(stream)`. The model's handlers determine how RF, ADC and wait blocks are interpreted. For ADC metadata, construct `SimulationResult(model, **tissue)`; it retains raw samples before model-specific post-processing.

## GPU kernels

{func}`cuda_available` reports whether a CUDA device and compatible BlochSim GPU kernels are available. The optional GPU kernel packages must match PyTorch's CUDA major version (`blochsim[cu11]`, `blochsim[cu12]` or `blochsim[cu13]`). The execution policy determines when the GPU is used; see {doc}`../explanations/execution`.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.cuda_available` | Whether compatible BlochSim GPU kernels and a CUDA device are available. |
