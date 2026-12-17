# Extended phase graphs

```{admonition} TL;DR
:class: tldr

- The extended phase graph describes a voxel by a few configuration states instead of many isochromats.
- RF pulses mix states within an order, gradients shift them between orders, relaxation scales them.
- It reproduces stimulated echoes exactly; truncating the states trades accuracy for speed.
```

The FSE of the previous page has a bright second echo that no exponential
explains. This page builds the model that does. An extended phase graph (EPG) is a way of simulating the signal of a pulse
sequence without tracking every spin. Instead of integrating the Bloch
equations over a population of isochromats, it describes the voxel by a short
list of numbers, the *configuration states*, and plays each event of the
sequence as a small linear operator on that list: an RF pulse mixes the states
within a dephasing order, a gradient moves them from one order to the next, and
relaxation scales them. The signal is read from one of them. The sections below
build the formalism from the isochromat picture, in the order a sequence
applies it, and end with the first echo of a fast spin echo computed by hand.

## Bloch simulation and EPG

A Bloch simulation follows the magnetization of many isochromats, spins that
share a resonance offset, through the equations of motion of each. The cost
grows with the number of isochromats, and a gradient that winds the voxel
many turns needs many of them to represent the phase it creates.

The EPG replaces the isochromats by the spatial harmonics of the voxel's
magnetization. When every gradient winds the voxel by whole turns, only
integer harmonics are populated, and their number is set by how many gradients
the sequence plays, not by a spatial resolution. For echo trains, spoiled and
balanced steady states and fingerprinting sequences, a few tens of states
reproduce the isochromat result, which is why the EPG is the standard fast
simulator for them. It is exact for these sequences up to truncation.

```{figure} /generated/figures/bloch_versus_epg.png
:width: 100%
:alt: Echo amplitudes of a 120 degree train from isochromat summation and from the EPG, and the error of each against the number of isochromats or orders.

The same 48-echo train summed over 8192 isochromats, over 16, and carried as
32 configuration orders. Right, the error against the number of isochromats or
orders; the isochromat sum converges once there are as many as the longest
winding of the train, and the EPG once it carries every order the train
populates.
```

```{attention}
The EPG carries one crusher moment per sequence, so a bipolar gradient pair or a
velocity-encoding lobe has no representation, and a field distribution within
the voxel is a Lorentzian line width, not a spatial ensemble.
```

## Dephasing

A voxel is an ensemble of isochromats. A gradient gives each a Larmor
frequency that depends on its position, so over an interval the phase they
acquire is linear in position: the ensemble winds into a helix and the voxel
sum falls. A gradient of the opposite sign unwinds it.

```{figure} /generated/figures/dephasing_helix.png
:width: 100%
:alt: Isochromats fanning out in the transverse plane as a gradient winds them.

Isochromats across one voxel, in the transverse plane, after gradient areas
winding zero, a quarter, one and three turns across it. The arrow is their
sum, which is the signal. Past one full turn the sum is near zero while the
ensemble remains ordered.
```

The winding is $k = \gamma \int G\,\mathrm{d}t$, the k-space coordinate of
imaging. A gradient acts on the ensemble only by changing $k$.

## Configuration states

Because the phase is linear in position, the transverse magnetization across
the voxel is a sum of spatial harmonics labelled by $k$. With
$M^{+}(r) = M_x + iM_y$, the **configuration states** are

$$
\tilde F^{+}(k) = \int_V M^{+}(r)\, e^{-ikr}\, \mathrm{d}^3r ,
$$

and the measured signal is $\tilde F^{+}(0)$. This is the configuration-state
treatment of echo trains of Hennig [^1].

Where:

- $M^{+}(r) = M_x(r) + iM_y(r)$ is the transverse magnetization at position $r$, dimensionless in units of $M_0$.
- $k$ is the dephasing order, the winding of the helix across the voxel, in rad per unit length.
- $V$ is the voxel volume.

```{figure} /generated/figures/configuration_states.png
:width: 100%
:alt: A spatially modulated magnetization profile beside its few Fourier coefficients.

Left, the transverse magnetization across a voxel part-way through a
sequence. Right, the same state as configuration amplitudes. A sequence that
winds by whole turns populates only integer orders.
```

The cost of the simulation is the number of orders the sequence populates, not
a spatial resolution.
## Transverse and longitudinal states

The two conjugate halves of the transverse magnetization move in opposite
directions under a gradient and are tracked separately as $\tilde F^{+}(k)$
and $\tilde F^{-}(k)$. Longitudinal magnetization is modulated across the
voxel too -- a pulse can store a dephased transverse state along $z$, where it
neither dephases further nor decays with $T_2$ -- so it has states
$\tilde Z(k)$.

```{figure} /generated/figures/state_ladder.png
:width: 100%
:alt: A grid of F-plus, F-minus and Z states over dephasing orders zero to four.

The state of a voxel: three families over the integer dephasing orders. A
gradient moves populations along the rows in opposite directions; an RF pulse
mixes them within a column. At order zero $\tilde F^{+}(0)$ and
$\tilde F^{-}(0)$ are complex conjugates, which is why order zero needs a rule
of its own in the shift.
```

## RF pulses

A hard pulse of flip angle $\alpha$ and phase $\varphi$ acts identically on
every order, as one 3x3 matrix applied to each column:

$$
\begin{pmatrix}\tilde F^{+}\\ \tilde F^{-}\\ \tilde Z\end{pmatrix}
\leftarrow
\mathbf{T}(\alpha, \varphi)
\begin{pmatrix}\tilde F^{+}\\ \tilde F^{-}\\ \tilde Z\end{pmatrix} .
$$

Where $\alpha$ is the flip angle in rad and $\varphi$ the RF phase in rad.

```{figure} /generated/figures/rf_operator.png
:width: 100%
:alt: The magnitude of the EPG rotation matrix at 30, 90 and 180 degrees.

The magnitude of $\mathbf{T}$ at three flip angles. 180° swaps the two
transverse families and inverts $\tilde Z$. 90° refocuses half, leaves half
dephasing, converts longitudinal magnetization into transverse, and stores half
of the transverse along $z$. A small flip angle leaves most of each state in
place.
```

Every pulse other than 0° and 180° splits each populated state three ways, so
the number of pathways grows with each pulse until relaxation and truncation
remove the weakest.

In the basis $(\tilde F^{+}, \tilde F^{-}, \tilde Z)$ the matrix for flip angle $\alpha$ and phase $\varphi$ is

$$
\mathbf{T}(\alpha,\varphi)=\begin{pmatrix}
\cos^2\frac{\alpha}{2} & e^{2i\varphi}\sin^2\frac{\alpha}{2} & -i e^{i\varphi}\sin\alpha\\
e^{-2i\varphi}\sin^2\frac{\alpha}{2} & \cos^2\frac{\alpha}{2} & i e^{-i\varphi}\sin\alpha\\
-\frac{i}{2}e^{-i\varphi}\sin\alpha & \frac{i}{2}e^{i\varphi}\sin\alpha & \cos\alpha
\end{pmatrix}.
$$

## Gradients

A gradient changes the winding, which in this basis is a shift by whole orders:

$$
\tilde F^{+}(k) \rightarrow \tilde F^{+}(k + \Delta k), \qquad
\tilde Z(k) \rightarrow \tilde Z(k).
$$

Where $\Delta k$ is the winding the gradient adds, in whole orders.

```{figure} /generated/figures/shift_operator.png
:width: 100%
:alt: Transverse state populations before and after a one-order shift.

One unbalanced gradient. Transverse states move up one order in
$\tilde F^{+}$ and down one in $\tilde F^{-}$. The order-zero entry
of $\tilde F^{+}$ is refilled with the conjugate of the state that moves down
to order zero in $\tilde F^{-}$.
```

## Relaxation and recovery

Between events transverse states decay by $E_2 = e^{-\Delta t / T_2}$ and
longitudinal states by $E_1 = e^{-\Delta t / T_1}$. Recovery adds
magnetization with no spatial modulation, so it enters $\tilde Z(0)$ alone.

Where $\Delta t$ is the interval in ms, $T_1$ and $T_2$ are the longitudinal and transverse relaxation times in ms, and $E_1$, $E_2$ are the attenuation factors, dimensionless.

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

The signal $\tilde F^{+}(0) = i$ has magnitude one again: the echo. The
pulse reversed the sign of the winding, so the second gradient unwound what the
first wound. With relaxation, each interval in between multiplies the transverse
states by $E_2$, and the echo has magnitude $e^{-\mathrm{TE}/T_2}$. The signs
follow the rotation convention of $\mathbf{T}$; the magnitudes do not depend on it.

## Phase graph and echoes

Plotting $k$ against time draws the pathways. Between pulses every
transverse pathway moves at a rate set by the gradients; at each pulse it
continues, reverses, or is stored along $z$. Wherever a transverse pathway
crosses $k = 0$ there is an echo, and the sample is the sum of every pathway
crossing there.

```{figure} /generated/figures/phase_graph.png
:width: 100%
:alt: A phase graph of a refocused train above the echo amplitudes blochsim computes.

Above, the phase graph of six refocusing pulses: solid lines are transverse
pathways, dotted lines magnetization stored along $z$, dashed verticals the
pulses. Below, the echo amplitudes blochsim computes. From the fourth pulse
on, each echo contains direct spin echoes and stimulated echoes.
```

With refocusing angles other than 180°, stimulated-echo pathways spend part
of their time along $z$ and arrive with less $T_2$ decay than their echo time
suggests, so the train is not mono-exponential.

```{figure} /generated/figures/mono_exponential.png
:width: 100%
:alt: Echo trains at three refocusing angles, and the T2 a mono-exponential fit returns for each.

Left, a 48-echo train at three refocusing angles beside $e^{-t/T_2}$. Right,
the $T_2$ a mono-exponential fit of each train returns. Only the 180° train
recovers the true value.
```

## Truncation

After $n$ shifts no state beyond order $n$ exists, and attenuation makes the far orders negligible before that, so the simulation carries a finite number of orders. The cost of a simulation is that number, not a spatial resolution.

```{figure} /generated/figures/truncation.png
:width: 100%
:alt: An unbalanced train simulated with different numbers of configuration orders, and the error of each.

Left, an unbalanced fingerprinting train carried with 2, 6 and 20 orders.
Right, the largest error against a 60-order reference, which falls
geometrically with the number of orders.
```

## Truncation in code

```python
for states in (2, 4, 16):
    fse = FSESimulator(ESP=10.0, TR=3000.0, states=states)
    print(states, fse.simulate(flip=flip, T1=830.0, T2=80.0, B1=0.7).abs())
```

```text
 2: 0.606 0.671 0.500 0.525 0.409 0.412 0.333 0.325
 4: 0.609 0.675 0.523 0.501 0.441 0.395 0.340 0.334
16: 0.608 0.673 0.522 0.500 0.441 0.391 0.346 0.321
```

- `states` is the number of dephasing orders $k$ kept; higher orders are
  dropped after every gradient.
- Two states hold the first two echoes but miss the pathways that refocus from
  the third echo on.
- Four states are close; sixteen reproduce the train of the previous page,
  which the default of ten already does at this echo count.
- The error of a truncated train grows with $T_2$ relative to the echo spacing
  or TR and with the train length: ten states that suit white and grey matter
  can miss a long-$T_2$ fluid by several percent of the train's peak. Raise
  `states` until the samples stop changing for the tissues of interest; a train
  with as many states as echoes is exact.

## Sequences as operator chains

A sequence is a list of events. Each event applies one of the operators above to every voxel: an excitation or refocusing pulse is $\mathbf{T}$, an unbalanced gradient is a shift by one order, a wait is relaxation and, with $B_0$ or $T_2^\prime$ declared, precession, and a readout records $\tilde F^{+}(0)$ and then applies its own dephasing. The simulators blochsim ships and custom signal models ({doc}`signal-model`) differ only in which events they list and with which handler each is played; the states, the operators and the kernels are the same. Because every operator is linear in the states and differentiable in its arguments, the derivative of the signal with respect to the tissue or to the sequence is available from the same pass ({doc}`derivatives`).

## Tissue terms beyond $T_1$ and $T_2$

```{figure} /generated/figures/epg_mechanism.png
:width: 100%
:alt: A phase graph of four refocusing pulses above simulated echo trains with B1, diffusion and a bound pool switched on in turn.

Above, the pathways of a refocused train: a pulse continues, reflects or
stores each state, and an echo forms where a transverse pathway reaches
$k = 0$. Below, the same train at 120° simulated with one tissue term at a
time; the crushers wind 20 turns across a 1 mm voxel.
```

### Pulse rotation

The RF definition decides, not the call: a rectangle without slice selection
is an instantaneous rotation, any other shape a Cayley–Klein pair tabulated
over slice position and effective flip angle, the hybrid Bloch–EPG treatment
of Guenthner et al.[^4]

### Off-resonance

Where the sequence winds at one steady rate, an order also measures how long a
state has dephased, and $B_0$ and $T_2'$ are applied to each sample from that
time: a gradient echo decays at $T_2^*$, a spin echo at $T_2$. Otherwise $B_0$
precesses the states interval by interval and $T_2'$ is refused.

The formalism follows Hennig[^1] and Weigel[^2], the second pools Malik et
al.[^3]

## Wrapping up

The EPG reproduces the real FSE train, stimulated echoes included, but only for a sequence written as a layout in Python. The scan that runs on the scanner is a Pulseq file, with its own timings and pulse shapes; restating it by hand invites mismatch. The next page reads the file itself ({doc}`description`).

```{note}
API: {class}`~blochsim.Simulator` (`states`), {class}`~blochsim.sequence.TissueProperties`.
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
