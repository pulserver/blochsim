# Sequence design

```{admonition} TL;DR
:class: tldr

- Differentiable sequence parameters can be optimized using a signal-model-derived objective.
- Bounds can constrain individual parameters, and Fisher information can quantify the predicted precision of a mapping protocol.
- Signal optimization does not establish hardware feasibility or scanner safety.
```

The signal model predicts both the contrast and the sensitivity to tissue properties for a candidate protocol. Sequence optimization uses those predictions to select parameters such as flip angles and timings.

## Protocol optimization

Specify a differentiable scalar objective, the sequence parameters to vary, and any bounds or other constraints. BlochSim computes the objective gradient through the simulated signal ({doc}`derivatives`).

For quantitative imaging, one objective is the Cramér–Rao bound:

$$
\operatorname{var}(\hat\theta_j) \ge [F^{-1}]_{jj},
$$

where $\hat\theta_j$ is a locally unbiased estimator of a tissue property and $F$ is the Fisher information matrix under the assumed signal and noise model. Minimizing this bound selects a protocol with lower theoretical variance, not necessarily the lowest actual error of a biased estimator. A different objective may instead target a property of the signal itself, such as the point-spread function of a refocusing train.

## Ernst angle

For an ideally spoiled gradient echo in steady state, ignoring the constant $T_2^*$ attenuation at a fixed TE, the signal magnitude is

$$
s(\alpha) = M_0\, \frac{(1 - E_1)\sin\alpha}{1 - E_1\cos\alpha}, \qquad E_1 = e^{-T_R/T_1}.
$$

Differentiating with respect to the flip angle $\alpha$ gives the maximum at $\cos\alpha=E_1$, the Ernst angle. For $T_R=T_1\ln 2$, the optimal flip angle is 60°. The following optimization starts at 10° and uses the simulator's derivatives to recover that analytical result.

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

The objective receives the optimized parameters as keyword arguments and returns a scalar. For a precision objective, compute the tissue Jacobian with {meth}`~blochsim.Simulator.jacobian` and pass it to {func}`~blochsim.optim.crlb`. For real unknowns and independent complex data, the Fisher matrix includes the contributions of real and imaginary channels. The diagonal of its inverse gives the individual variance bounds when the Fisher matrix is nonsingular. Dividing by the squared tissue parameter expresses a bound on relative variance. Independent acquisitions contribute additive Fisher information.

For image-quality objectives, the signal itself may suffice, for example when evaluating a point-spread function from an echo train and a prescribed view order.

### Limits and parameterization

{class}`~blochsim.optim.Bounded` maps an unconstrained variable to a specified interval with a scaled sigmoid. A bare tensor remains unconstrained. A protocol may also be parameterized by fewer variables (for example a long refocusing train represented by three control angles). Penalties can encode preferences such as shorter scan time. Hard coupled constraints, waveform rasterization, scanner-specific RF and gradient limits and safety certification require separate verification; a bounded flip angle alone does not ensure a feasible scanner protocol.

### Design result

{meth}`~blochsim.optim.SequenceDesign.minimize` uses Adam (200 iterations and learning rate 0.05 by default) unless a different `optimizer_factory` is supplied. It returns a `SequenceOptimization` containing the optimized, detached `parameters` and the objective history `loss`. Inspect the history and evaluate the final protocol to assess convergence and sensitivity to initialization.



```{note}
API: {class}`~blochsim.optim.SequenceDesign`, {class}`~blochsim.optim.Bounded`, {func}`~blochsim.optim.crlb`.
```

```{tip}
Gallery:

- {doc}`../generated/autoexamples/03-sequence-optimization/01-echo-train-design`: refocusing angles of a fast spin echo designed for sharpness, contrast and RF power, then a segmented 3D protocol.
- {doc}`../generated/autoexamples/03-sequence-optimization/02-joint-relaxometry`: a DESPOT protocol designed against the Cramér-Rao bound and checked by fitting a BrainWeb slice.
- {doc}`../generated/autoexamples/03-sequence-optimization/03-rf-pulse-design`: the samples of a slice-selective pulse designed through a Bloch simulation over a range of B1.
```
