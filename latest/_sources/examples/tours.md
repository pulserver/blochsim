# Tours

Independent examples applying the methods introduced in the {doc}`course`. Each lists its prerequisites.

## Built-in signal models

Built-in signal models grouped by imaging application, with comparisons against analytical results or other models.

| Example | Contents |
| --- | --- |
| {doc}`T1 and B1 mapping sequences </generated/autoexamples/06-sequences/01-t1-mapping>` | T1 mapping: inversion recovery, Look-Locker, MOLLI, MPRAGE, MPnRAGE, IR-bSSFP; B1 mapping: double-angle method |
| {doc}`/generated/autoexamples/06-sequences/02-steady-states-and-echo-trains` | Spoiled and balanced steady states, fmSSFP, HSFP, hyperecho and stimulated echo |
| {doc}`/generated/autoexamples/06-sequences/03-water-fat-diffusion-perfusion-exchange` | Water-fat gradient echoes, diffusion, ASL and CEST |

```{toctree}
:hidden:

/generated/autoexamples/06-sequences/01-t1-mapping
/generated/autoexamples/06-sequences/02-steady-states-and-echo-trains
/generated/autoexamples/06-sequences/03-water-fat-diffusion-perfusion-exchange
```

## Parameter mapping

T1, T2 and M0 estimation using simulated BrainWeb data.

| Example | Contents |
| --- | --- |
| {doc}`/generated/autoexamples/02-parameter-inference/01-dictionary-matching` | MRF dictionary matching, low-rank and clustered |
| {doc}`/generated/autoexamples/02-parameter-inference/02-lookup-table` | MP2RAGE T1 lookup table |
| {doc}`/generated/autoexamples/02-parameter-inference/03-nonlinear-least-squares` | Multi-echo spin echo T2 fit by nonlinear least squares |
| {doc}`/generated/autoexamples/02-parameter-inference/04-perk` | PERK estimation of T1, T2 and M0, with uncertainty |

```{toctree}
:hidden:

/generated/autoexamples/02-parameter-inference/01-dictionary-matching
/generated/autoexamples/02-parameter-inference/02-lookup-table
/generated/autoexamples/02-parameter-inference/03-nonlinear-least-squares
/generated/autoexamples/02-parameter-inference/04-perk
```

## Sequence design

Optimization of sequence parameters using differentiable signal models.

| Example | Contents |
| --- | --- |
| {doc}`/generated/autoexamples/03-sequence-optimization/01-echo-train-design` | FSE refocusing flip-angle optimization for image sharpness |
| {doc}`/generated/autoexamples/03-sequence-optimization/02-joint-relaxometry` | DESPOT flip angles by Cramér-Rao bound |
| {doc}`/generated/autoexamples/03-sequence-optimization/03-rf-pulse-design` | B1-robust slice-selective RF pulse by optimal control |
| {doc}`/generated/autoexamples/03-sequence-optimization/04-prescribed-trains` | 3D FSE refocusing trains by prescribed echo amplitudes, Busse trains and equivalent TE |

```{toctree}
:hidden:

/generated/autoexamples/03-sequence-optimization/01-echo-train-design
/generated/autoexamples/03-sequence-optimization/02-joint-relaxometry
/generated/autoexamples/03-sequence-optimization/03-rf-pulse-design
/generated/autoexamples/03-sequence-optimization/04-prescribed-trains
```

## Model-based reconstruction

Parameter maps reconstructed from k-space with the signal model in the forward
operator.

| Example | Contents |
| --- | --- |
| {doc}`/generated/autoexamples/04-model-based-imaging/01-linear-subspace` | Linear subspace reconstruction of radial multi-echo spin echo |
| {doc}`/generated/autoexamples/04-model-based-imaging/02-nonlinear-inversion` | T2 mapping by nonlinear model-based inversion |

```{toctree}
:hidden:

/generated/autoexamples/04-model-based-imaging/01-linear-subspace
/generated/autoexamples/04-model-based-imaging/02-nonlinear-inversion
```

## Synthetic data

Training data for a learned reconstruction.

| Example | Contents |
| --- | --- |
| {doc}`/generated/autoexamples/05-misc/01-synthetic-data` | Synthetic MRF training data |

```{toctree}
:hidden:

/generated/autoexamples/05-misc/01-synthetic-data
```
