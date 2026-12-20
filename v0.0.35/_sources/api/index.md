# API reference

Browse the public API by subpackage. For the physics and numerical methods, see {doc}`../explanations/index`. BlochSim provides signal models and their derivatives for estimation, reconstruction and sequence optimization; encoding and nonlinear reconstruction solvers are supplied by external packages such as bartorch.

| Page | Module | Contents |
| --- | --- | --- |
| {doc}`model` | `blochsim` | SignalModel, handlers, model operator, temporal basis |
| {doc}`simulators` | `blochsim.models` | Built-in signal models |
| {doc}`sim` | `blochsim.simulators` | One-shot simulation functions |
| {doc}`operators` | `blochsim.operators` | Physical operations and composition |
| {doc}`magnetization` | `blochsim.magnetization` | Magnetization state for custom operators |
| {doc}`sequence` | `blochsim.sequence` | Sequence descriptions, RF definitions, expert engine API |
| {doc}`estimators` | `blochsim.estimators` | Dictionary matching, lookup tables, PERK |
| {doc}`optim` | `blochsim.optim` | Sequence parameter optimization |
| {doc}`trains` | `blochsim.trains` | Refocusing trains from a prescribed echo signal |

```{toctree}
:hidden:
:maxdepth: 1

model
simulators
sim
operators
magnetization
sequence
estimators
optim
trains
```
