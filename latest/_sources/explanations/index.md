# Explanations

BlochSim simulates MR signal evolution and its derivatives. The explanations introduce the signal-model interface, its extended phase graph implementation and the sequence description used to reconstruct events from acquisition files. They then describe the numerical methods that use the signal model for parameter mapping, model-based reconstruction and protocol optimization.

| Page | Topic |
| --- | --- |
| {doc}`signal-model` | Sequence parameters, tissue properties and the signal-model interface. |
| {doc}`epg` | Magnetization pathways, RF pulses, dephasing, relaxation and stimulated echoes. |
| {doc}`description` | Sequence descriptions from Python, Pulseq or an MRD stream. |
| {doc}`derivatives` | Derivatives of the signal with respect to tissue and sequence parameters. |
| {doc}`execution` | Parallel simulation and memory management. |
| {doc}`parameter-estimation` | Dictionary matching, lookup tables, PERK and nonlinear least squares. |
| {doc}`model-based-reconstruction` | Direct parameter estimation from k-space and temporal subspace reconstruction. |
| {doc}`sequence-design` | Differentiable optimization of sequence parameters. |

```{toctree}
:hidden:
:maxdepth: 1

signal-model
epg
description
derivatives
execution
parameter-estimation
model-based-reconstruction
sequence-design
```
