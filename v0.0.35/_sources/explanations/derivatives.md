# Derivatives

```{admonition} TL;DR
:class: tldr

- Forward-mode differentiation computes the signal Jacobian with respect to tissue properties for fitting or precision analysis.
- Reverse-mode differentiation computes gradients of a scalar objective with respect to sequence parameters.
- Supported event-based kernels propagate derivatives analytically; no finite-difference step size is required.
```

The same signal model is used for simulation, parameter estimation and protocol optimization. These latter tasks require derivatives with respect to different sets of variables.

## Jacobians of a signal model

A signal $s(\theta, p)$ depends on tissue properties $\theta$ and sequence
parameters $p$. Its derivative with respect to $\theta$ is the Jacobian
$$
J_{ij} = \frac{\partial s_i}{\partial \theta_j},
$$

where $s_i$ is the $i$-th signal sample and $\theta_j$ a tissue property (for example $T_2$ in ms). The Jacobian describes the local signal sensitivity to the parameters and enters the normal equations of a nonlinear least-squares fit, as well as the Fisher information matrix.

There are typically many readouts and relatively few tissue parameters. Forward mode efficiently evaluates a Jacobian column per direction. Conversely, an optimization may involve hundreds of protocol parameters and a scalar objective. Reverse mode efficiently computes all of the corresponding objective derivatives in one backward pass. In both cases the derivatives follow the operations of the signal model rather than approximating perturbations of its inputs by finite differences.

## Forward and reverse mode

```{figure} /generated/figures/derivative_cost.png
:width: 100%
:alt: Cost in simulations against the number of derivatives, rising for forward mode and flat for reverse mode.

Forward-mode cost increases with the number of differentiation directions. Reverse mode evaluates the derivatives of a scalar objective together; its cost also depends on the event count and parameterization. Measured on the
machine that built this page; the ratios depend on the schedule and the
hardware.
```

### Derivative of one echo

Take the $n$-th ideal echo, $s(T_2) = e^{-\mathrm{TE}/T_2}$ with $\mathrm{TE} = n\,\mathrm{ESP}$. Forward-mode differentiation propagates both the value and its directional derivative through each operation. Represent the input by the dual number $T_2 + \varepsilon$, where $\varepsilon^2=0$ and the coefficient of $\varepsilon$ is initially one. Then

$$
-\frac{\mathrm{TE}}{T_2 + \varepsilon} = -\frac{\mathrm{TE}}{T_2} + \varepsilon\,\frac{\mathrm{TE}}{T_2^2},
\qquad
s = e^{-\mathrm{TE}/T_2}\left(1 + \varepsilon\,\frac{\mathrm{TE}}{T_2^2}\right),
$$

and the coefficient of $\varepsilon$ is $\partial s / \partial T_2 = (\mathrm{TE}/T_2^2)\, e^{-\mathrm{TE}/T_2}$. For
the eighth echo at ESP = 10 ms, $\mathrm{TE} = T_2 = 80$ ms, this is $e^{-1}/80 = 0.0046$ per ms.

For a real-valued illustrative echo, consider the squared error $L=(s-s_0)^2$. Reverse mode starts with $\partial L/\partial s=2(s-s_0)$ and applies the chain rule to obtain the derivative with respect to $T_2$. For a complex signal and a real loss, PyTorch uses the real and imaginary components consistently in the corresponding vector–Jacobian product.

### Derivatives in code

```python
signal, dT2 = fse.jacobian("T2", flip=flip, T1=830.0, T2=80.0, B1=0.7)
dT2.abs()
```

```text
tensor([0.0010, 0.0017, 0.0024, 0.0027, 0.0032, 0.0032, 0.0035, 0.0035])
```

The call returns the complex echo train and its derivative with respect to $T_2$ (per millisecond). In this example the magnitude of the derivative tends to increase with echo time. That alone does not determine the precision of a joint fit: the sensitivity to other unknowns and the noise also matter.

Passing a sequence of property names, for example `("T2", "B1")`, returns a Jacobian with a parameter axis immediately before the sample axis, `(*voxel_shape, parameters, samples)`.

### Forward-mode tissue derivatives

The signal model treats voxels independently. Seeding the same differentiation direction in every voxel gives one property derivative per voxel in a directional pass. The work scales with the number of voxels, events and retained configuration states, and with the number of requested differentiation directions. The forward-mode kernels propagate the value and tangent of each state together (dual numbers).

### Reverse-mode sequence derivatives

The event-based adjoint computes the gradient of a scalar loss with respect to supported flip angles, phases and event durations. The forward sweep stores periodic state checkpoints; the backward sweep recomputes the intervening event segments. Checkpointing reduces the memory required for intermediate states at the cost of recomputation. To use the adjoint, construct the differentiable sequence parameters as PyTorch tensors, form the scalar loss from the simulated signal and call `backward()`.

### Precision and the Fisher information

For additive independent Gaussian noise of variance $\sigma^2$ in each real and imaginary component of the signal and real-valued parameters, the Fisher information is

$$
F = \frac{\operatorname{Re}(J^\mathsf{H} J)}{\sigma^2},
$$

where $J$ is the Jacobian of the signal, $J^\mathsf{H}$ its conjugate transpose
and $\sigma^2$ the noise variance of each channel, in the squared unit of the
signal. {func}`~blochsim.optim.crlb` returns the diagonal of $F^{-1}$. A design that minimizes a bound requires differentiating the tissue Jacobian with respect to sequence parameters, i.e. forward mode inside reverse mode on the supported paths.



```{note}
API: {meth}`~blochsim.SignalModel.jacobian`, {func}`~blochsim.optim.crlb`.
```

```{tip}
Gallery:

- {doc}`../generated/autoexamples/01-framework/01-first-simulation`: tissue derivatives of an FSE signal.
- {doc}`../generated/autoexamples/02-parameter-inference/04-perk`: comparison of PERK prediction errors with the Cramér–Rao bound.
- {doc}`../generated/autoexamples/03-sequence-optimization/01-echo-train-design`: optimization of FSE refocusing angles using reverse-mode derivatives.
- {doc}`../generated/autoexamples/04-model-based-imaging/02-nonlinear-inversion`: the Jacobian inside a model-based reconstruction.
- {doc}`../generated/autoexamples/03-sequence-optimization/02-joint-relaxometry`: protocol design using the Cramér–Rao bound.
```
