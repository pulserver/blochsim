# Model-based reconstruction

```{admonition} TL;DR
:class: tldr

- A signal model can be included directly in the MRI forward model to estimate parameter maps from k-space data.
- A temporal subspace gives a linear reconstruction of coefficient images followed by parameter estimation.
- Nonlinear reconstruction retains the signal model and uses its Jacobian in iterative Gauss–Newton methods.
```

When every contrast is reconstructed independently, undersampling and noise can distort the measured temporal signal evolution. Model-based reconstruction instead uses the expected signal evolution as part of the encoding model.

## Fitting in k-space

The predicted k-space signal for a set of tissue maps $\theta$ is

$$
y = P\,\mathcal{F}\,C\,M(\theta),
$$

where $M$ is the voxel-wise signal model, $C$ denotes multiplication by receive coil sensitivities, $\mathcal{F}$ is Fourier encoding and $P$ is the sampling operator for each contrast. By relating the contrasts through the signal model, the reconstruction may reduce the number of independent unknowns and improve conditioning under undersampling; identifiability still depends on the acquisition and model.

If signal evolutions can be approximated in a low-dimensional temporal basis, the coefficient images can be reconstructed by linear methods. Alternatively, the nonlinear signal model can be retained in the forward operator $F(\theta)$, with Gauss–Newton steps based on its Jacobian.

## Three echoes of one voxel

Consider one fully sampled voxel ($P$, $\mathcal{F}$ and $C$ are identities), with a known $T_2$ and three ideal spin echoes. For $e^{-\mathrm{ESP}/T_2}=0.5$, the evolution normalized to the first echo is $m=(1,0.5,0.25)$. The forward operator for this simplified example is $y=a\,m$, where $a$ is the first-echo amplitude. For measurements $y=(2.1,0.9,0.55)$, the least-squares estimate is

$$
\hat a = \frac{m^\mathsf{H} y}{m^\mathsf{H} m} = \frac{2.1 + 0.45 + 0.1375}{1 + 0.25 + 0.0625} = 2.0476.
$$

The known echo decay reduces the three signal values to one unknown amplitude. In an encoded experiment with multiple real-valued unknown parameters, let $J=\partial F/\partial\theta$ and $r=y-F(\theta)$. A damped least-squares Gauss–Newton step solves

$$
\bigl(\operatorname{Re}(J^\mathsf{H}J)+\lambda I\bigr)\delta
= \operatorname{Re}(J^\mathsf{H}r),
$$

where $J$ includes both encoding and signal-model derivatives, and $\lambda$ is the damping parameter.

## The operator in code

```python
from blochsim import ModelOperator
from blochsim.models import MultiEchoModel

TE = torch.tensor([10.0, 20.0, 40.0, 80.0])  # ms
operator = ModelOperator(
    MultiEchoModel(TE=TE, T1=1000.0), "T2", bounds={"T2": (10.0, 300.0)}
)
maps = operator.initial((64, 64), T2=80.0)
operator.names, operator.A(maps)[0, 0].abs()
```

```text
(('T2', 'amplitude.real', 'amplitude.imag'), tensor([0.8825, 0.7788, 0.6065, 0.3679]))
```

- The unknowns are stacked on a last channel axis: $T_2$ and the complex
  amplitude.
- A scaled sigmoid parameterizes $T_2$ within 10–300 ms, so the optimization variable itself is unconstrained.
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
operator; the masked FFT is bartorch's, the figure uses conjugate gradients for subspace reconstruction and bartorch's `nlop.irgnm` for nonlinear reconstruction. Errors are the mean relative T2 error inside the phantom.
```

### Forward operator

The forward operator is the chain

$$
F = P\,\mathcal{F}\,C\,M
$$

of sampling $P$, Fourier encoding $\mathcal{F}$, coil sensitivities $C$ and the
signal model $M$. The temporal signal evolution enters through $M$; the encoding and sampling also depend on how the acquisition is performed. {class}`~blochsim.ModelOperator` is $M$: maps in `(..., channels)`,
images out in `(..., contrasts)`. The encoding receives the contrast axis at
axis 1, as deepinv and mri-nufft lay it out.

### Linear subspace reconstruction

An estimator fitted with `rank` stores a {class}`~blochsim.Subspace`. Its {attr}`~blochsim.Subspace.basis_transposed` property gives the basis in the `(rank, contrasts)` layout used by MRI-NUFFT's `MRISubspace`; BART's `pics -B` and bartorch's `basis=` use `subspace.basis.mT` instead, consistent with their different conjugation conventions.

The coefficient reconstruction is linear, so a least-squares objective is convex; uniqueness depends on the encoding and any constraints or regularization. {meth}`~blochsim.estimators.DictionaryMatcher.from_coefficients` accepts the reconstructed coefficients directly. The required rank is determined by the singular-value spectrum of the simulated signals and the desired approximation accuracy.

### Nonlinear model-based reconstruction

An iterative solver can compute Gauss–Newton steps without forming a dense Jacobian. Applying $J$ consists of the model's `A_jvp` followed by encoding; applying its adjoint consists of the adjoint encoding followed by `A_vjp`. bartorch's `nlop.SignalModel` supplies these products to `nlop.irgnm`, its iteratively regularized Gauss–Newton solver. For deepinv integration, the `physics()` wrapper instead permits differentiation of the encoding and model composition through autograd.



```{note}
API: {class}`~blochsim.ModelOperator`, {class}`~blochsim.Subspace`.
```

```{tip}
Gallery:

- {doc}`../generated/autoexamples/04-model-based-imaging/01-linear-subspace`: radial multi-echo T2 by gridding, per-echo CG, and a rank-3 subspace reconstruction with mri-nufft.
- {doc}`../generated/autoexamples/04-model-based-imaging/02-nonlinear-inversion`: the same data reconstructed by bartorch's Gauss-Newton method with the model inside the operator.
```
