# Explanations

| Page | What it explains |
| --- | --- |
| {doc}`signal-model` | How a sequence and a tissue become a signal: handlers, layout and conventions. |
| {doc}`epg` | The extended phase graph formalism: dephasing, configuration states, pulses, gradients and relaxation. |
| {doc}`description` | How a Pulseq file or a scanner stream is read as a timeline of RF, ADC and wait events. |
| {doc}`derivatives` | Forward-mode tissue derivatives, reverse-mode sequence derivatives and the Cramér-Rao bound. |
| {doc}`execution` | Parallelism over voxels, chunking and where a simulation runs. |
| {doc}`parameter-estimation` | Dictionary matching, lookup tables and PERK as solutions of an inverse problem. |
| {doc}`model-based-reconstruction` | Reconstructing parameter maps from k-space with the signal model in the forward operator. |
| {doc}`sequence-design` | Choosing protocol parameters by gradient descent on a cost, including precision. |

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
