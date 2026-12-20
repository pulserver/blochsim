# Signal models

```{eval-rst}
.. currentmodule:: blochsim
```

{class}`SignalModel` is the signal-model interface shared by the estimators, reconstruction adapters and sequence optimizer.

To implement an event-based model, declare `properties` (the tissue-property mapping), optionally `tissue_defaults` and an explicit `handlers` mapping, and implement {meth}`~SignalModel.layout` to return the timed operators of one repetition. Use {meth}`~SignalModel.evaluate` instead for an analytical model. Imported sequence descriptions use the class's handlers without calling its layout. Construct the model with default acquisition parameters or change them with {meth}`~SignalModel.bind`. Calls to {meth}`~SignalModel.__call__` can override these defaults.

This unbalanced inversion-prepared train illustrates the layout:

```python
import torch

from blochsim import SignalModel
from blochsim.sequence import (
    EventHandlers,
    excitation,
    ideal_inversion,
    sample_then_shift,
)


class SSFPMRF(SignalModel):
    properties = {"T1": "t1_ms", "T2": "t2_ms"}
    handlers = EventHandlers(
        excitation=excitation, inversion=ideal_inversion, readout=sample_then_shift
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

Call a custom model to simulate the signal or pass it to an estimator or reconstruction operator. Sequence optimization uses a differentiable objective defined from the same model:

```python
from blochsim import ModelOperator, Subspace
from blochsim.estimators import DictionaryMatcher, PERK
from blochsim.optim import Bounded, SequenceDesign, crlb

signal = mrf(T1=1000.0, T2=80.0)
t2_grid = torch.linspace(30.0, 150.0, 50)
matcher = DictionaryMatcher(mrf).fit(T1=1000.0, T2=t2_grid)
maps = matcher.map(signal)
perk = PERK(mrf).fit(T1=1000.0, T2=(30.0, 150.0), samples=1000, seed=0)
basis = Subspace.fit(mrf(T1=1000.0, T2=t2_grid), rank=2)
operator = ModelOperator(mrf.bind(T1=1000.0), "T2", amplitude=False)


def cost(flip):
    _, jac = mrf.jacobian(("T2",), T1=1000.0, T2=80.0, flip=flip)
    return crlb(jac).sum()


design = SequenceDesign(cost, flip=Bounded(torch.tensor([5.0, 10.0, 20.0]), 1.0, 40.0))
result = design.minimize(iterations=10)
```

The example optimizes the T2 sensitivity of the model, not the physical feasibility of the Pulseq sequence.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.SignalModel` | Base class for a signal model. |

## Handlers

Declare handlers on the concrete model class. To change one slot in an existing model, subclass it and set `handlers = dataclasses.replace(BaseModel.handlers, readout=MyOperator)`. Each handler is an operator class (see {doc}`operators`); operators can be composed using `@`.

| Attribute | Event | Default |
| --- | --- | --- |
| `excitation` | RF, use *excitation* | `Excitation` |
| `refocusing` | RF, use *refocusing* | `Refocusing` |
| `inversion` | RF, use *inversion* | `IdealInversion` |
| `saturation` | RF, use *saturation* | `OffResonancePulse` |
| `preparation` | RF, use *preparation* | Preserve event |
| `other` | RF, use *other* | Preserve event |
| `unknown` | RF, use unspecified | Preserve event |
| `readout` | ADC, with the gradients after it | `Sample` |
| `wait` | Pulseq block without RF or ADC; synthetic wait | `Wait` |

For imports, handlers receive the RF, ADC or wait metadata documented by {class}`~blochsim.EventHandlers`. Models with per-event or protocol-dependent gradient actions require a concrete subclass with an explicit handler mapping for importing a reduced description. Synthetic SPGR trains and stimulated-echo layouts pass the event-specific `action` keyword to their readout handler. Every Pulseq block without RF or ADC supplies its duration to the wait handler. The default free evolution is implicit in the event timestamps. Custom wait handlers require block durations, which reduced MRD descriptions may lack. Finite RF waveforms are defined by the protocol; conflicting RF handler overrides are rejected rather than ignored.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.EventHandlers` | Map event roles to operator classes. |

## Model operator

{class}`ModelOperator` maps parameter arrays `(..., channels)` to contrast images `(..., contrasts)` and supplies Jacobian-vector and adjoint products. It supports a complex amplitude and box bounds on the physical parameters. bartorch's `nlop.SignalModel` adapts an existing BlochSim model operator to a nonlinear BART operator; `nlop.BlochSignalModel` provides a convenience constructor. {meth}`ModelOperator.physics` wraps the model for deepinv. See {doc}`../explanations/model-based-reconstruction`.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.ModelOperator` | Evaluate a signal model over parameter maps and provide Jacobian products. |

## Temporal basis

{attr}`Subspace.basis_transposed` provides the basis in `(rank, contrasts)` order for compatible subspace encoding operators. The {doc}`estimators` can use the same temporal basis.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.Subspace` | Orthonormal temporal basis of a set of signals, for subspace reconstruction. |

## GPU kernels

{func}`cuda_available` reports whether a CUDA device and compatible BlochSim GPU kernels are available. The optional GPU kernel packages must match PyTorch's CUDA major version (`blochsim[cu11]`, `blochsim[cu12]` or `blochsim[cu13]`). The execution policy determines when the GPU is used; see {doc}`../explanations/execution`.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.cuda_available` | Whether compatible BlochSim GPU kernels and a CUDA device are available. |
