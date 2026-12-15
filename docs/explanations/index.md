# Explanations

blochsim computes the signal a pulse sequence records from a tissue, with the extended phase graph formalism carrying the stimulated echoes that imperfect pulses create. The sequence comes either from a layout written in Python or from its Pulseq file, and the same kernels return the derivatives of the signal with respect to tissue properties and sequence parameters, for one voxel or a whole volume. Those derivatives turn the simulator into parameter estimation from images, model-based reconstruction from k-space and protocol design. The pages below follow one fast spin echo of white matter at 7 T, whose nominal 180° refocusing pulses reach only 126° where $B_1 = 0.7$, from its echoes to a $T_2$ map and the refocusing angles that measure it best.

| Page | Question it answers |
| --- | --- |
| {doc}`signal-model` | Which events does the fast spin echo play, and in which order? |
| {doc}`epg` | What do those events do to the magnetization, and why is the second echo brighter than the first? |
| {doc}`description` | How is the same scan simulated from its Pulseq file instead of restated by hand? |
| {doc}`derivatives` | How do the echoes change with $T_2$, $B_1$ and the refocusing angles? |
| {doc}`execution` | How do the echoes and their derivatives run for every voxel of a volume? |
| {doc}`parameter-estimation` | How do echo images become $T_2$ and $B_1$ maps? |
| {doc}`model-based-reconstruction` | How are the maps fitted to undersampled k-space instead of to aliased echo images? |
| {doc}`sequence-design` | Which refocusing angles measure $T_2$ best? |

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
