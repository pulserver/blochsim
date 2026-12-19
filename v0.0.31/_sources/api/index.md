# API reference

Browse the public API by subpackage. For the physics and numerical methods, see {doc}`../explanations/index`. BlochSim provides signal models and their derivatives for estimation, reconstruction and sequence optimization; encoding and nonlinear reconstruction solvers are supplied by external packages such as bartorch.

| Page | Module | Contents |
| --- | --- | --- |
| {doc}`model` | `blochsim` | Simulator base class, simulate(), handlers, model operator, temporal basis |
| {doc}`simulators` | `blochsim.simulators` | Shipped sequences |
| {doc}`sequence` | `blochsim.sequence` | Operators, sequence descriptions, RF definitions |
| {doc}`estimators` | `blochsim.estimators` | Dictionary matching, lookup tables, PERK |
| {doc}`optim` | `blochsim.optim` | Sequence parameter optimization |
| {doc}`trains` | `blochsim.trains` | Refocusing trains from a prescribed echo signal |

```{toctree}
:hidden:
:maxdepth: 1

model
simulators
sequence
estimators
optim
trains
```
