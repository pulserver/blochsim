# Sequence design

```{admonition} TL;DR
:class: tldr

- Protocol parameters are chosen by gradient descent on a cost computed from the simulated signal.
- Limits are kept by bounded parameterizations, and precision costs use the Cramér-Rao bound.
- The Ernst angle is recovered as the simplest case.
```

The previous pages simulate, differentiate and invert the fast spin echo for
fixed refocusing angles. This page chooses them. Protocol parameters, such as flip angles, repetition times or echo train
lengths, are chosen by minimizing a cost computed from what the sequence records.

## Protocol optimization

Choosing a protocol means choosing parameters such as flip angles, repetition
times and echo spacing so that the measurement is as useful as possible. The
simulator gives the signal for any candidate protocol, so the choice is an
optimization: write a cost that is low for a good protocol, differentiate it
with respect to the parameters ({doc}`derivatives`), and descend.

What *useful* means is the cost. For quantitative mapping it is precision. The
Cramér-Rao bound

$$
\operatorname{var}(\hat\theta_j) \ge [F^{-1}]_{jj}
$$

is the lowest variance any unbiased estimator $\hat\theta_j$ of the tissue
property $\theta_j$ can reach with this protocol, where $F$ is the Fisher
information of the signal ({doc}`derivatives`). A protocol that
minimizes the bound makes the parameters least sensitive to noise. For image
quality it is a property of the signal itself, such as the width of the point
spread function of an echo train. Either way the cost is a function of the
simulated signal, so a design needs no more than a simulator and the limits
the parameters must respect.

## Ernst angle

The spoiled gradient echo signal is

$$
s(\alpha) = M_0\, \frac{(1 - E_1)\sin\alpha}{1 - E_1\cos\alpha}, \qquad E_1 = e^{-T_R/T_1},
$$

where $\alpha$ is the flip angle, $T_R$ the repetition time and $T_1$ the longitudinal
relaxation time, both in ms. The cost $-s(\alpha)$ is minimal where its derivative
vanishes, at $\cos\alpha = E_1$, the Ernst angle. For $T_R = T_1 \ln 2$, $E_1 = 0.5$ and
the optimum is $\alpha = 60°$. A design starting from 10° descends the
gradient of $-s$ and converges to it, which checks the optimizer against a
closed form. The same loop designs parameters with no
closed form, such as 120 refocusing angles of an echo train, because the
gradient comes from the simulator and not from a formula.

## Design in code

```python
import math
from blochsim.optim import Bounded, SequenceDesign
from blochsim.simulators import SPGRSimulator

spgr = SPGRSimulator(TR=830.0 * math.log(2), TE=2.0)  # TR = T1 ln 2


def cost(flip):
    return -spgr.simulate(flip=flip, T1=830.0, T2star=40.0).abs().sum()


result = SequenceDesign(cost, flip=Bounded(torch.tensor([10.0]), 1.0, 90.0)).minimize(
    iterations=300
)
result.parameters["flip"]
```

```text
tensor([60.])
```

- The cost is any differentiable function of the sequence parameters; here it
  is the negative signal of a spoiled gradient echo.
- `Bounded` keeps the flip angle between 1° and 90° while Adam steps on it.
- The result is the Ernst angle, $\arccos(e^{-\mathrm{TR}/T_1}) = 60°$ for
  $\mathrm{TR} = T_1 \ln 2$.

## Cost functions and limits

```{figure} /generated/figures/sequence_design.png
:width: 100%
:alt: Cost against step, the start and designed flip angles of four SPGR and four bSSFP scans, and the relative Cramér-Rao bound on T1 and T2 before and after.

Four SPGR and four bSSFP flip angles designed for a joint fit of T1, T2, M0
and B0 in white and grey matter at 0.5 % noise. The cost is the log of the
summed relative Cramér-Rao bounds of T1 and T2. The angles collapse onto a few
values; one bSSFP angle ends at its 70° limit.
```

### Cost function

The cost takes the designed parameters by keyword and returns one number. A
precision design asks its simulators for {meth}`~blochsim.Simulator.jacobian`
with respect to the estimated tissue properties and passes the result to
{func}`~blochsim.optim.crlb`, which returns the diagonal of the inverse Fisher matrix,
counting real and imaginary channels as separate measurements. Dividing each
bound by its parameter squared makes the terms dimensionless; taking the
logarithm makes the gradient independent of the noise level. A block that is
blind to a parameter contributes a zero row, and the Fisher matrix sums the
information of all blocks. An image-quality design reads the signal alone, for
example the width of the point spread function an echo train produces.

### Limits and parameterization

{class}`~blochsim.optim.Bounded` optimizes an unconstrained variable whose scaled
sigmoid is the parameter, so no iterate leaves the limits; a bare tensor is
left unconstrained. A limit the scanner cannot exceed belongs in `Bounded`; a
preference such as RF power or scan time belongs in the cost as a penalty. The
number of free variables is a choice of parameterization: a 120-echo train can
be written as a function of three control angles and designed over those.

### Design result

{meth}`~blochsim.optim.SequenceDesign.minimize` runs Adam (200 steps, learning rate
0.05 by default; `optimizer_factory` replaces it) and returns a
`SequenceOptimization`: `parameters`, a dictionary of detached values inside
their limits, and `loss`, the cost at every step, from which convergence is
read.

## Wrapping up

The FSE has now been modelled, computed with its stimulated echoes, read from its file, differentiated, run over a volume, inverted into a $T_2$ map from images and from k-space, and its refocusing train designed. Every stage uses the same signal model.

```{note}
API: {class}`~blochsim.optim.SequenceDesign`, {class}`~blochsim.optim.Bounded`, {func}`~blochsim.optim.crlb`.
```

```{tip}
Gallery:

- {doc}`../generated/autoexamples/03-sequence-optimization/01-echo-train-design`: refocusing angles of a fast spin echo designed for sharpness, contrast and RF power, then a segmented 3D protocol.
- {doc}`../generated/autoexamples/03-sequence-optimization/02-joint-relaxometry`: a DESPOT protocol designed against the Cramér-Rao bound and checked by fitting a BrainWeb slice.
- {doc}`../generated/autoexamples/03-sequence-optimization/03-rf-pulse-design`: the samples of a slice-selective pulse designed through a Bloch simulation over a range of B1.
```
