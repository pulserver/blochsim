# Signal models

```{eval-rst}
.. currentmodule:: blochsim
```

{class}`SignalModel` is the signal-model interface shared by the estimators, reconstruction adapters and sequence optimizer.

An {class}`EPGModel` implements a timed layout using magnetization operators. A {class}`ClosedFormModel` computes the signal directly from a formula. Construct a concrete model with its protocol and fixed tissue properties; values passed to the call override them. Use `diff=` to return the signal and its tissue Jacobian. The model also supplies derivatives to application wrappers.

This unbalanced inversion-prepared train illustrates the layout:

```python
import torch

from blochsim import EventHandlers, EPGModel
from blochsim.operators import Excitation, IdealInversion, SampleThenShift


class SSFPMRF(EPGModel):
    properties = {"T1": "t1_ms", "T2": "t2_ms"}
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

This simplified example samples immediately after each excitation; the built-in MRF model additionally specifies the echo timing. An analytical model can instead compute the signal directly from the tissue properties (see the {doc}`../examples/course` for implementations).

## Model classes

| Object | Description |
| --- | --- |
| {obj}`~blochsim.SignalModel` | Common interface for simulation and derivatives. |
| {obj}`~blochsim.EPGModel` | Event-based signal model with a timed operator layout. |
| {obj}`~blochsim.ClosedFormModel` | Analytical signal model without an event layout. |

## Tissue properties

Model catalogue pages distinguish protocol parameters from the tissue properties supplied when calling the model. The same tissue values can be fixed at construction. The full set of supported EPG tissue inputs is documented in {meth}`~blochsim.EPGModel.__call__`; closed-form models accept only their declared `properties`.

## Imported acquisitions

Construct a concrete EPG model with `FSEModel.from_pulseq("train.seq")` or read an MRD stream with `FSEModel.from_mrd(stream)`. The model's handlers determine how RF, ADC and wait blocks are interpreted. For ADC metadata, call the imported model with `return_result=True`.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.SimulationResult` | Sampled signals, timestamps and acquisition indices. |

## GPU kernels

{func}`cuda_available` reports whether a CUDA device and compatible BlochSim GPU kernels are available. The optional GPU kernel packages must match PyTorch's CUDA major version (`blochsim[cu11]`, `blochsim[cu12]` or `blochsim[cu13]`). The execution policy determines when the GPU is used; see {doc}`../explanations/execution`.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.cuda_available` | Whether compatible BlochSim GPU kernels and a CUDA device are available. |
