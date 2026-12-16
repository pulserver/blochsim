# Model-based reconstruction

```{admonition} TL;DR
:class: tldr

- The signal model sits inside the forward operator, and maps are fitted to k-space directly.
- A linear route projects onto a temporal subspace; a nonlinear route solves Gauss-Newton steps.
- Undersampled echo images no longer need to be reconstructed one by one.
```

The previous page fitted $T_2$ to images of the fast spin echo echoes. Parameter maps are reconstructed directly from k-space, with the signal model
inside the forward operator rather than fitted to images afterwards.

## Fitting in k-space

Parameter maps are usually estimated in two steps: reconstruct one image per
contrast, then fit the signal model in each voxel. When the contrasts are
undersampled, the first step produces aliased images and the second fits their
artifacts. Model-based reconstruction fits the maps directly to the measured
k-space $y$. The forward operator maps parameter maps $\theta$ to the k-space
that would be measured:

$$
y = P\,\mathcal{F}\,C\,M(\theta),
$$

where $y$ is the measured k-space, $\theta$ the parameter maps, $M$ the signal model of the sequence, $C$ the coil sensitivities,
$\mathcal{F}$ the Fourier transform and $P$ the sampling of each contrast.
The unknowns are the few maps rather than one image per contrast, so
undersampling that makes each contrast ill-posed can leave the maps determined.

Two routes follow. If the signal evolution lies in a low-dimensional temporal
subspace, $M$ is replaced by a basis and the unknowns are the coefficients; the
problem is linear. Otherwise $M$ is kept as it is and the problem is solved
by Gauss-Newton: at each step $F(\theta)$ is linearized with the Jacobian of
$M$, the damped linear problem is solved, and the maps are updated.

## Three echoes of one voxel

Take one voxel, full sampling ($P$ and $\mathcal{F}$ identity, one coil) and three
echoes of the fast spin echo with a known $T_2$, $e^{-\mathrm{ESP}/T_2} = 0.5$, so the
shape is $m = (1, 0.5, 0.25)$, so the only
unknown is $M_0$. The forward operator is $y = M_0\, m$. With the measurement
$y = (2.1, 0.9, 0.55)$, the least-squares map is

$$
\hat M_0 = \frac{m^\mathsf{H} y}{m^\mathsf{H} m} = \frac{2.1 + 0.45 + 0.1375}{1 + 0.25 + 0.0625} = 2.05,
$$

where $m^\mathsf{H}$ is the conjugate transpose. One unknown replaces three
contrast values. With undersampling, $P$ removes samples from each contrast
but the one unknown is still determined by the remaining ones, whereas an
image per contrast would not be. When the model has several parameters,
$m$ becomes the Jacobian $J$ and the same normal equations
$(J^\mathsf{H} J + \lambda I)\,\delta = J^\mathsf{H} r$ give each Gauss-Newton step $\delta$, where
$r$ is the residual in k-space and $\lambda$ the damping.

## The operator in code

```python
from blochsim import ModelOperator
from blochsim.simulators import MultiEchoSimulator

TE = torch.tensor([10.0, 20.0, 40.0, 80.0])  # ms
operator = ModelOperator(
    MultiEchoSimulator(TE=TE, T1=1000.0), "T2", bounds={"T2": (10.0, 300.0)}
)
maps = operator.initial((64, 64), T2=80.0)
operator.names, operator.A(maps)[0, 0].abs()
```

```text
(('T2', 'amplitude.real', 'amplitude.imag'), tensor([0.8825, 0.7788, 0.6065, 0.3679]))
```

- The unknowns are stacked on a last channel axis: $T_2$ and the complex
  amplitude.
- $T_2$ is stored through a logit onto its bounds, so a solver step can never
  leave 10 to 300 ms.
- `A` maps the parameter maps to one image per echo; an encoding operator
  applied after it gives k-space, and `A_jvp` and `A_vjp` give the products a
  Gauss-Newton solver needs.

## Linear and nonlinear routes

```{figure} /generated/figures/model_based_reconstruction.png
:width: 100%
:alt: Four T2 maps of a disc phantom: the truth, zero-filled images matched to a dictionary, a rank-3 subspace reconstruction, and a Gauss-Newton reconstruction.

An 8-echo spin echo (TE 10 to 150 ms) on a 48 × 48 phantom, sampled at one
phase-encode line in three per echo, shifted from echo to echo, plus six
central lines. blochsim supplies the dictionary, the basis and the model
operator; the masked FFT is bartorch's, the conjugate-gradient solve of the
subspace route is written in the figure's code, and the nonlinear route is
bartorch's `nlop.IRGNM`. Errors are the mean relative T2 error inside the phantom.
```

### Forward operator

The forward operator is the chain

$$
F = P\,\mathcal{F}\,C\,M
$$

of sampling $P$, Fourier encoding $\mathcal{F}$, coil sensitivities $C$ and the
signal model $M$. Only $M$ depends on
the sequence. {class}`~blochsim.ModelOperator` is $M$: maps in `(..., channels)`,
images out in `(..., contrasts)`. The encoding receives the contrast axis at
axis 1, as deepinv and mri-nufft lay it out.

### Linear route

An estimator fitted with `rank` carries a {class}`~blochsim.Subspace`.
{attr}`~blochsim.Subspace.basis_transposed` gives the basis as `(rank, contrasts)`, the
layout mri-nufft's `MRISubspace` reads; BART's `pics -B` and bartorch's
`basis=` contract without its conjugate and read `subspace.basis.mT`. The reconstruction
is linear in the coefficients, has one minimum and needs no starting point.
{meth}`~blochsim.estimators.DictionaryMatcher.from_coefficients` then maps the coefficients
without projecting them again. A signal that needs many components, such as a
phase-modulated train or a model with several parameters, gives no small
basis.

### Nonlinear route

Each Gauss-Newton step linearizes $F$ at the current maps and solves the
damped least-squares problem for the step. With an encoding, the step is
solved by an iterative solver from products alone: one encoding application
and one `A_jvp` forward, one adjoint encoding and one `A_vjp` back. These are
the three products bartorch's `nlop.ModelOperator` hands to BART, so the loop
is BART's iteratively regularized Gauss-Newton method. Composing through
`physics()` instead lets deepinv differentiate the whole chain by autograd,
which gives up these analytic products.

## Wrapping up

The map is now limited by the noise and by how much each echo says about $T_2$ and $B_1$, which the protocol decides: the refocusing angles and the echo spacing. Choosing them is the last stage ({doc}`sequence-design`).

```{note}
API: {class}`~blochsim.ModelOperator`, {class}`~blochsim.Subspace`.
```

```{tip}
Gallery:

- {doc}`../generated/autoexamples/04-model-based-imaging/01-linear-subspace`: radial multi-echo T2 by gridding, per-echo CG, and a rank-3 subspace with mri-nufft.
- {doc}`../generated/autoexamples/04-model-based-imaging/02-nonlinear-inversion`: the same data reconstructed by bartorch's Gauss-Newton method with the model inside the operator.
```
