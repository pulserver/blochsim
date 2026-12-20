# Extended phase graphs

```{admonition} TL;DR
:class: tldr

- The extended phase graph (EPG) represents spatial magnetization as a series of configuration states.
- RF pulses mix transverse and longitudinal states. Gradients shift transverse states between orders, while relaxation attenuates the states and restores equilibrium longitudinal magnetization.
- EPG models both spin and stimulated echo pathways. Accuracy depends on the physical assumptions and on retaining enough configuration orders.
```

An isochromat represents spins with the same resonance frequency and local field. For a sequence with gradients and RF pulses, the magnetization of an ensemble of isochromats can be described by a Fourier expansion of its spatial phase. EPG propagates the coefficients of this expansion instead of integrating the Bloch equations for every isochromat.

## Bloch simulation and EPG

In an isochromat simulation, the spatial sampling must be sufficiently fine to resolve the modulation introduced by the gradients. EPG instead tracks the associated spatial harmonics. When dephasing moments are multiples of a common reference moment, the resulting states lie on an integer-order grid. The number of orders required depends on the sequence, not on the number of spatial samples.

For many echo trains and steady-state sequences, tens of configuration orders suffice. EPG can reproduce the corresponding isochromat simulation to numerical precision when the physical models agree and all relevant orders are retained.

```{figure} /generated/figures/bloch_versus_epg.png
:width: 100%
:alt: Echo amplitudes of a 120 degree train from isochromat summation and from the EPG, and the error of each against the number of isochromats or orders.

Left: signals from a 48-echo train calculated using 8192 and 16 isochromats, and using 32 EPG orders. Right: simulation error versus the number of isochromats or EPG orders. Isochromat sampling must resolve the spatial modulation of the magnetization, and EPG must retain the configuration orders that contribute to the signal.
```

```{attention}
BlochSim's EPG uses one reference crusher moment per description. It does not represent an arbitrary series of gradient moments, such as a bipolar velocity-encoding pair. Its intravoxel static off-resonance distribution is represented by a Lorentzian linewidth, not an arbitrary spatial ensemble.
```

## Dephasing

A gradient moment corresponding to $\Delta k$ configuration orders changes the transverse phase:

$$
\tilde F^{+}(k) \rightarrow \tilde F^{+}(k + \Delta k), \qquad
\tilde F^{-}(k) \rightarrow \tilde F^{-}(k - \Delta k), \qquad
\tilde Z(k) \rightarrow \tilde Z(k).
$$

BlochSim shifts by one order for each of its dephasing operators unless the selected event convention prescribes ideal spoiling or rephasing.

```{figure} /generated/figures/shift_operator.png
:width: 100%
:alt: Transverse state populations before and after a one-order shift.

One unbalanced gradient. Transverse states move up one order in
$\tilde F^{+}$ and down one in $\tilde F^{-}$. The order-zero entry
of $\tilde F^{+}$ is refilled with the conjugate of the state that moves down
to order zero in $\tilde F^{-}$.
```

## Relaxation and recovery

Over an interval $\Delta t$, the transverse configuration states are multiplied by $E_2=e^{-\Delta t/T_2}$ and the longitudinal states by $E_1=e^{-\Delta t/T_1}$. Relaxation towards thermal equilibrium adds $M_0(1-E_1)$ to $\tilde Z(0)$; higher longitudinal orders do not receive a recovery term. These expressions assume a single pool and uniform relaxation within the voxel.

```{figure} /generated/figures/relaxation.png
:width: 100%
:alt: Relaxation curves, and longitudinal state populations before and after an interval.

Left, the two attenuation factors for white matter at 3 T. Right, 100 ms of
longitudinal relaxation on a set of $\tilde Z$ states: every order is scaled
by $E_1$, and only order zero gains $M_0(1 - E_1)$.
```

## First echo of a fast spin echo

The smallest sequence with an echo is a 90° pulse, a gradient, a 180° pulse and a
gradient of the same area. Take no relaxation, both pulses of phase zero, and
write the state at each order as $(\tilde F^{+}, \tilde F^{-}, \tilde Z)$.
Only the orders that are populated are listed.

1. Equilibrium: $k = 0$ holds $(0, 0, 1)$.
2. 90° pulse. $\mathbf{T}(90°, 0)$ turns $\tilde Z$ into transverse states:
   $k = 0$ holds $(-i, i, 0)$. The signal $\tilde F^{+}(0)$ has magnitude one.
3. Gradient, $\Delta k = +1$. $\tilde F^{+}$ moves up one order and $\tilde F^{-}$
   down one: $k = 1$ holds $(-i, 0, 0)$ and $k = -1$ holds $(0, i, 0)$. Order zero
   is empty, so the signal is zero: the voxel is dephased, though no
   magnetization was lost.
4. 180° pulse. $\mathbf{T}(180°, 0)$ swaps $\tilde F^{+}$ and $\tilde F^{-}$ within each
   order and inverts $\tilde Z$: $k = 1$ holds $(0, -i, 0)$ and $k = -1$ holds
   $(i, 0, 0)$.
5. Gradient, $\Delta k = +1$. The $\tilde F^{+}$ state at $k = -1$ moves to $k = 0$
   and the $\tilde F^{-}$ state at $k = 1$ moves to $k = 0$: $k = 0$ holds
   $(i, -i, 0)$.

The signal $\tilde F^{+}(0) = i$ has magnitude one again: the echo. The 180° pulse reverses the transverse phase pattern, so the second gradient rephases the magnetization dephased by the first. With relaxation, each interval in between multiplies the transverse
states by $E_2$, and the echo has magnitude $e^{-\mathrm{TE}/T_2}$. The signs
follow the rotation convention of $\mathbf{T}$; the magnitudes do not depend on it.

## Phase graph and echoes

A phase graph represents the order $k$ of each coherence pathway over time. Gradients change the order of transverse pathways, and RF pulses mix transverse and longitudinal states. An echo forms when transverse pathways refocus at order zero. The measured sample is their coherent sum at the readout time.

```{figure} /generated/figures/phase_graph.png
:width: 100%
:alt: A phase graph of a refocused train above the echo amplitudes blochsim computes.

Above, the phase graph of six refocusing pulses: solid lines are transverse
pathways, dotted lines magnetization stored along $z$, dashed verticals the
pulses. Below, the echo amplitudes blochsim computes. Imperfect refocusing generates stored longitudinal pathways, which can return to the transverse plane and contribute stimulated echoes at subsequent readouts.
```

With refocusing angles other than 180°, stimulated-echo pathways spend part
of their time along $z$ and arrive with less $T_2$ decay than their echo time
suggests, so the train is not mono-exponential.

```{figure} /generated/figures/mono_exponential.png
:width: 100%
:alt: Echo trains at three refocusing angles, and the T2 a mono-exponential fit returns for each.

Left, a 48-echo train at three refocusing angles beside $e^{-t/T_2}$. Right,
the $T_2$ a mono-exponential fit of each train returns. In this example, the ideal 180° train recovers the true value; a mono-exponential model is biased for the other refocusing angles.
```

## Truncation

After $n$ unit shifts, no configuration order beyond $n$ can have been generated from equilibrium. In practice, relaxation may make the contribution of high orders negligible before this limit. Truncating the EPG state accelerates simulation but can remove pathways that later refocus; assess convergence by increasing the state count.

```{figure} /generated/figures/truncation.png
:width: 100%
:alt: An unbalanced train simulated with different numbers of configuration orders, and the error of each.

Left: an unbalanced fingerprinting train simulated with 2, 6 and 20 orders.
Right, the largest error against a 60-order reference, illustrating how the simulated error decreases as the retained order count increases for this particular train.
```

## Truncation in code

```python
for states in (2, 4, 16):
    fse = FSEModel(ESP=10.0, TR=3000.0, states=states)
    print(states, fse(flip=flip, T1=830.0, T2=80.0, B1=0.7).abs())
```

```text
 2: 0.606 0.671 0.500 0.525 0.409 0.412 0.333 0.325
 4: 0.609 0.675 0.523 0.501 0.441 0.395 0.340 0.334
16: 0.608 0.673 0.522 0.500 0.441 0.391 0.346 0.321
```

- `states` is the number of retained configuration orders; higher orders are
  dropped after every gradient.
- With two states, the first two echoes agree closely with the larger-state reference, but subsequent echoes are affected by truncation.
- Four orders give smaller errors on this example. Ten (the default) and sixteen orders reproduce the reference echo train at the displayed precision.
- Truncation errors can increase for long echo trains and tissues with long $T_2$: ten orders may be sufficient for white and grey matter but can produce several percent error for a fluid with long $T_2$. Raise
  `states` until the samples stop changing for all tissues of interest. The
  echo count alone is not an exact bound on EPG order: the gradient shifts
  and repetition history determine the largest possible order.

## Sequences as operator chains

BlochSim evaluates the event sequence by applying RF rotations, dephasing, relaxation and readout operators to the configuration states. The operators are linear or affine in the state for a given parameter set, and their supported continuous arguments are differentiable ({doc}`derivatives`). Different sequence models can share these operators while specifying different event schedules.

## Tissue terms beyond $T_1$ and $T_2$

```{figure} /generated/figures/epg_mechanism.png
:width: 100%
:alt: A phase graph of four refocusing pulses above simulated echo trains with B1, diffusion and a bound pool switched on in turn.

Above, the pathways of a refocused train: a pulse continues, reflects or
stores each state, and an echo forms where a transverse pathway reaches
$k = 0$. Below, the same train at 120° simulated with one tissue term at a
time; the crushers produce 20 cycles of phase variation across a 1 mm voxel.
```

### Pulse rotation

A rectangular pulse without slice selection is represented as an instantaneous rotation. Supported shaped or slice-selective pulses use the Cayley–Klein rotation computed from the RF waveform, with tables over slice position and effective flip angle where applicable. This is the hybrid Bloch–EPG approach described by Guenthner et al. [^4]

### Off-resonance

For sequences with the required regular dephasing schedule, the configuration order can be related to the unrefocused evolution time. BlochSim then uses that time to apply a voxel's off-resonance $B_0$ and static Lorentzian broadening $T_2'$, recovering $T_2^*$ decay in gradient echoes and refocusing static dephasing in spin echoes. For other event schedules, off-resonance precession is applied interval by interval; $T_2'$ is not supported on those paths.

The EPG formalism follows Hennig [^1] and Weigel [^2]; multipool extensions follow Malik et al. [^3]



```{note}
API: {class}`~blochsim.SignalModel` (`states`), {class}`~blochsim.sequence.TissueProperties`.
```

```{tip}
Gallery:

- {doc}`../generated/autoexamples/01-framework/05-advanced-physics`: each tissue term added to a fingerprinting train in turn.
- {doc}`../generated/autoexamples/03-sequence-optimization/01-echo-train-design`: refocusing flip angles of a fast spin echo designed through its simulated echo train.
- {doc}`../generated/autoexamples/03-sequence-optimization/03-rf-pulse-design`: a slice-selective pulse designed through the Cayley–Klein rotation of its samples.
```

## References

[^1]: Hennig J. Multiecho imaging sequences with low refocusing flip angles.
    J Magn Reson 1988;78:397-407. https://doi.org/10.1016/0022-2364(88)90128-X

[^2]: Weigel M. Extended phase graphs: dephasing, RF pulses, and echoes - pure
    and simple. J Magn Reson Imaging 2015;41(2):266-295.
    https://doi.org/10.1002/jmri.24619

[^3]: Malik SJ, Teixeira RPAG, Hajnal JV. Extended phase graph formalism for
    systems with magnetization transfer and exchange. Magn Reson Med
    2018;80(2):767-779. https://doi.org/10.1002/mrm.27040

[^4]: Guenthner C, Amthor T, Doneva M, Kozerke S. A unifying view on extended
    phase graphs and Bloch simulations for quantitative MRI. Sci Rep
    2021;11:21289. https://doi.org/10.1038/s41598-021-00233-6
