# Derivatives

```{admonition} TL;DR
:class: tldr

- Tissue derivatives (forward mode) serve fitting and Cramér-Rao bounds.
- Sequence derivatives (reverse mode) serve protocol design.
- Both come from the kernels that compute the signal, never from finite differences.
```

The fast spin echo of the previous pages returns echoes for a given $T_2$ and
given refocusing angles. The derivative of the signal with respect to tissue properties serves to fit,
map or bound them; the derivative with respect to the sequence serves to
design it. Both are computed by the same fused kernels that compute the
signal.

## Jacobians of a signal model

A signal $s(\theta, p)$ depends on tissue properties $\theta$ and sequence
parameters $p$. Its derivative with respect to $\theta$ is the Jacobian
$$
J_{ij} = \frac{\partial s_i}{\partial \theta_j},
$$

where $s_i$ is the $i$-th sample of the signal, in units of $M_0$, and $\theta_j$ the
$j$-th tissue property, in its own unit (ms for $T_1$ and $T_2$, Hz for $B_0$).
Each entry is how much a sample moves when a property changes. A fit follows it downhill to find the properties that
explain a measurement, and the Cramér-Rao bound is built from it ({func}`~blochsim.optim.crlb`).
The derivative with respect to $p$ tells a design how to change the flip angles
or timings to lower a cost.

The two derivatives are computed differently because their shapes differ.
There are few tissue properties and many samples, so each property is
differentiated in its own pass, and the passes run side by side over all
voxels: *forward mode*. There are many sequence parameters and one cost, so
a single backward pass that yields the derivative with respect to every
parameter at once is cheaper: *reverse mode*, the same algorithm as
backpropagation in a neural network. Finite differences are not used. They
need one extra simulation per parameter, and their accuracy depends on a step
that has to be chosen.

## Forward and reverse mode

```{figure} /generated/figures/derivative_cost.png
:width: 100%
:alt: Cost in simulations against the number of derivatives, rising for forward mode and flat for reverse mode.

Forward mode costs one pass per direction; reverse mode costs a fixed number
of simulations whatever the number of sequence parameters. Measured on the
machine that built this page; the ratios depend on the schedule and the
hardware.
```

### Derivative of one echo

Take the $n$-th ideal echo, $s(T_2) = e^{-\mathrm{TE}/T_2}$ with $\mathrm{TE} = n\,\mathrm{ESP}$. Forward mode carries a dual number, a value
and its derivative along one direction, through each operation. Seed $T_2$ with
derivative one, $T_2 + \varepsilon$ with $\varepsilon^2 = 0$. Then

$$
-\frac{\mathrm{TE}}{T_2 + \varepsilon} = -\frac{\mathrm{TE}}{T_2} + \varepsilon\,\frac{\mathrm{TE}}{T_2^2},
\qquad
s = e^{-\mathrm{TE}/T_2}\left(1 + \varepsilon\,\frac{\mathrm{TE}}{T_2^2}\right),
$$

and the coefficient of $\varepsilon$ is $\partial s / \partial T_2 = (\mathrm{TE}/T_2^2)\, e^{-\mathrm{TE}/T_2}$. For
the eighth echo at ESP = 10 ms, $\mathrm{TE} = T_2 = 80$ ms, this is $e^{-1}/80 = 0.0046$ per ms.

Reverse mode computes the same number for a cost. With $L = (s - s_0)^2$, where $s_0$
is a target signal, the backward pass starts at $\partial L / \partial s = 2(s - s_0)$ and
multiplies by $\partial s / \partial T_2$ on the way back. One backward pass gives the
derivative with respect to every input at once, which is why it serves the
many parameters of a sequence.

### Derivatives in code

```python
signal, dT2 = fse.jacobian("T2", flip=flip, T1=830.0, T2=80.0, B1=0.7)
dT2.abs()
```

```text
tensor([0.0010, 0.0017, 0.0024, 0.0027, 0.0032, 0.0032, 0.0035, 0.0035])
```

- One call returns the echoes and their derivative with respect to $T_2$, per
  ms, from the same pass through the kernel.
- The derivative grows along the train: late echoes say most about $T_2$,
  early echoes mostly about $M_0$ and $B_1$.
- Passing several names, such as `("T2", "B1")`, returns one column per name.

### Forward-mode tissue derivatives

Voxels are independent, so a tangent of ones along one property gives that
property's derivative in every voxel in one pass. The cost scales with the
number of properties differentiated and not with the voxels or samples. The
kernels carry a tangent beside each state value (dual numbers: the value and
its derivative along one direction, propagated through every operator), so each
operator is differentiated exactly rather than by finite differences.

### Reverse-mode sequence derivatives

A design cost is one number over tens to hundreds of flip angles. The adjoint
kernel walks the event stream backwards and returns the gradient with respect
to every flip angle, phase and duration together. The forward sweep stores the state only at
checkpoints, every few events, and the reverse sweep recomputes each stretch
between two checkpoints from the one before it. Memory therefore grows with the
number of checkpoints, not with the number of events, at the price of one
extra forward evaluation of each stretch. No wrapper is needed: the
engine reads which inputs require a gradient and selects the adjoint kernel.

### Precision and the Fisher information

For independent Gaussian noise on the real and imaginary channels, the Fisher
information is

$$
F = \frac{\operatorname{Re}(J^\mathsf{H} J)}{\sigma^2},
$$

where $J$ is the Jacobian of the signal, $J^\mathsf{H}$ its conjugate transpose
and $\sigma^2$ the noise variance of each channel, in the squared unit of the
signal. {func}`~blochsim.optim.crlb` returns the diagonal of $F^{-1}$. A design that minimizes a bound therefore differentiates a Jacobian
with respect to the sequence: forward mode inside reverse mode, both in the
kernels.

## Wrapping up

The Jacobian of one voxel takes one pass per tissue property. A $T_2$ map needs it, or the signal, for every voxel of a brain, and a dictionary or a reconstruction needs it at every step; one voxel at a time is too slow ({doc}`execution`).

```{note}
API: {meth}`~blochsim.Simulator.jacobian`, {func}`~blochsim.optim.crlb`.
```

```{tip}
Gallery:

- {doc}`../generated/autoexamples/01-framework/01-first-simulation`: a Jacobian from a functional form.
- {doc}`../generated/autoexamples/02-parameter-inference/04-perk`: a reported uncertainty against the Cramer-Rao bound.
- {doc}`../generated/autoexamples/03-sequence-optimization/01-echo-train-design`: reverse mode on a refocusing train.
- {doc}`../generated/autoexamples/04-model-based-imaging/02-nonlinear-inversion`: the Jacobian inside a model-based reconstruction.
- {doc}`../generated/autoexamples/03-sequence-optimization/02-joint-relaxometry`: a schedule designed for Cramer-Rao precision.
```
