# Signal models

```{eval-rst}
.. currentmodule:: blochsim
```

{class}`SignalModel` is the signal-model interface shared by the estimators, reconstruction adapters and sequence optimizer.

To implement an event-based model, declare `properties` (the tissue-property mapping), optionally `tissue_defaults` and an `operators` preset, and implement {meth}`~SignalModel.layout` to return the timed operators of one repetition. Use {meth}`~SignalModel.evaluate` instead for an analytical model. Imported sequence descriptions use the class's handlers without calling its layout. Construct the model with default acquisition parameters or change them with {meth}`~SignalModel.bind`. Calls to {meth}`~SignalModel.__call__` can override these defaults.

This unbalanced inversion-prepared train illustrates the layout:

```python
import torch

from blochsim import SignalModel
from blochsim.sequence import UNBALANCED_OPERATORS

class SSFPMRF(SignalModel):
    properties = {"T1": "t1_ms", "T2": "t2_ms"}
    operators = UNBALANCED_OPERATORS
    states = 10

    def layout(self, *, flip, TR, TI=0.0):
        parts = [self.operators.inversion(duration_s=TI * 1e-3)]
        for angle in torch.deg2rad(torch.as_tensor(flip)):
            parts += [
                self.operators.excitation(angle),
                self.operators.readout(duration_s=TR * 1e-3),
            ]
        return parts

mrf = SSFPMRF(flip=[5., 10., 20.], TR=12., TI=100.)
signal = mrf(T1=1000., T2=80.)
```

This simplified example samples immediately after each excitation; the built-in MRF model additionally specifies the echo timing. An analytical model can instead compute the signal directly from the tissue properties (see the {doc}`../examples/course` for implementations).

The custom model is usable by the same consumers as a built-in model. `Simulator` wraps the model for forward simulation with optional tissue derivatives. Estimators and reconstruction operators take the same model, while sequence optimization uses a differentiable objective defined from the model:

```python
from blochsim import ModelOperator, Simulator, Subspace
from blochsim.estimators import DictionaryMatcher, PERK
from blochsim.optim import Bounded, SequenceDesign, crlb

simulation = Simulator(mrf)
signal = simulation.simulate(T1=1000., T2=80.)
t2_grid = torch.linspace(30., 150., 50)
matcher = DictionaryMatcher(mrf).fit(T1=1000., T2=t2_grid)
maps = matcher.map(signal)
perk = PERK(mrf).fit(T1=1000., T2=(30., 150.), samples=1000, seed=0)
basis = Subspace.fit(mrf(T1=1000., T2=t2_grid), rank=2)
operator = ModelOperator(mrf.bind(T1=1000.), "T2", amplitude=False)

def cost(flip):
    _, jac = mrf.jacobian(("T2",), T1=1000., T2=80., flip=flip)
    return crlb(jac).sum()

design = SequenceDesign(
    cost, flip=Bounded(torch.tensor([5., 10., 20.]), 1., 40.)
)
result = design.minimize(iterations=10)
```

The example optimizes the T2 sensitivity of the model, not the physical feasibility of the Pulseq sequence.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.SignalModel` | Base class for a signal model. |
| {obj}`~blochsim.Simulator` | Forward-simulation consumer of a signal model. |
| {obj}`~blochsim.simulate` | Simulate an existing model, optionally returning its tissue Jacobian. |

## Handlers

Use `dataclasses.replace(preset, readout=my_handler)` to override a handler slot, then assign the result to the class or pass it as `operators=` to a model instance. Each handler is a callable that returns a {doc}`sequence` operator; operators can be composed using `@`.

| Attribute | Event | Default |
| --- | --- | --- |
| `excitation` | RF, use *excitation* or none | `Excitation` |
| `refocusing` | RF, use *refocusing* | `Refocusing` |
| `inversion` | RF, use *inversion* | `Inversion` |
| `saturation` | RF, use *saturation* | `Saturation` |
| `preparation` | RF, use *preparation* | `Excitation` |
| `other` | RF, use *other* | `Excitation` |
| `readout` | ADC, with the gradients after it | `AdcSample` |
| `delay` | wait, with or without a gradient | `Delay` |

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
