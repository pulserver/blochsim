# Explanations

These pages follow one acquisition from start to finish: a fast spin echo of
white matter at 7 T, eight refocusing pulses of nominal 180° that reach only
126° because the transmit field is low in this voxel ($B_1 = 0.7$). The
echoes it records do not decay as an exponential, so the familiar
$e^{-n\,\mathrm{ESP}/T_2}$ gives a wrong $T_2$. Each page removes one
obstacle between that scan and a correct $T_2$ map, and ends with the
obstacle the next page takes up.

The signal model states which events the scan plays and in which order. The
extended phase graph computes what those events do to the magnetization,
stimulated echoes included. The sequence description reads the same scan from
its Pulseq file instead of restating it. Derivatives of the echoes with
respect to $T_2$, $B_1$ and the refocusing angles make fitting and design
possible, and the execution policy runs all of this over a whole volume.
Parameter estimation then turns echo images into $T_2$ and $B_1$ maps;
model-based reconstruction fits the maps directly to undersampled k-space;
sequence design closes the loop by choosing the refocusing angles that measure
$T_2$ best.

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
