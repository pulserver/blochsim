# Extended phase graphs

```{admonition} TL;DR
:class: tldr

- A voxel is held as configuration states over integer dephasing orders; the signal is the order-zero transverse state.
- Pulses rotate within an order, gradients shift between orders, and relaxation, exchange, diffusion and flow act between events.
- Every term beyond $T_1$ and $T_2$ is a tissue property: $B_1$, $B_0$, $T_2'$, $D$, $v$, and up to five further pools.
```

An extended phase graph (EPG) is a way of simulating the signal of a pulse
sequence without tracking every spin. Instead of integrating the Bloch
equations over a population of isochromats, it describes the voxel by a short
list of numbers, the *configuration states*, and plays each event of the
sequence as a small linear operator on that list: an RF pulse mixes the states
within a dephasing order, a gradient moves them from one order to the next, and
relaxation scales them. The signal is read from one of them. The sections build
the formalism from the isochromat picture, in the order a sequence applies it.
Operator detail: {doc}`../developer-guide/internals/epg`.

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
simulator for them. It is exact for these sequences up to truncation; what it
cannot represent is listed under *Division of responsibility*.

```{figure} /generated/figures/bloch_versus_epg.png
:width: 100%
:alt: Echo amplitudes of a 120 degree train from isochromat summation and from the EPG, and the error of each against the number of isochromats or orders.

The same 48-echo train summed over 8192 isochromats, over 16, and carried as
32 configuration orders. Right, the error against the number of isochromats or
orders; the isochromat sum converges once there are as many as the longest
winding of the train, and the EPG once it carries every order the train
populates.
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

```{figure} /generated/figures/relaxation.png
:width: 100%
:alt: Relaxation curves, and longitudinal state populations before and after an interval.

Left, the two attenuation factors for white matter at 3 T. Right, 100 ms of
longitudinal relaxation on a set of $\tilde Z$ states: every order is scaled
by $E_1$, and only order zero gains $M_0(1 - E_1)$.
```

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

## What a sequence plays

A sequence is a list of events. Each event applies one of the operators above to every voxel: an excitation or refocusing pulse is $\mathbf{T}$, an unbalanced gradient is a shift by one order, a wait is relaxation and, with $B_0$ or $T_2^\prime$ declared, precession, and a readout records $\tilde F^{+}(0)$ and then applies its own dephasing. The simulators blochsim ships and custom signal models ({doc}`signal-model`) differ only in which events they list and with which handler each is played; the states, the operators and the kernels are the same. Because every operator is linear in the states and differentiable in its arguments, the derivative of the signal with respect to the tissue or to the sequence is available from the same pass ({doc}`derivatives`).

## Capabilities

::::{container} capabilities

- **Carries the states $F^+_k$, $F^-_k$ and $Z_k$ up to the order set by `states`.**

  :::{dropdown} Show code and tests
  Code: {class}`~blochsim.Simulator` (`states`), `EpgEngine.simulate` (`nstates`). Tests: *a refocused train agrees echo for echo*; *a spoiled train agrees over two hundred repetitions* (`test_against_epgpy.py`).
  :::
- **Plays an unbalanced gradient as a shift by one order, and ideal spoiling as the loss of every transverse order.**

  :::{dropdown} Show code and tests
  Code: {func}`~blochsim.sequence.DephasingGradient`, {func}`~blochsim.sequence.Spoil`. Tests: *the hyperecho train matches crushed isochromats*; *rf spoiled flash matches crushed isochromats* (`test_epg_trains.py`).
  :::
- **Scales each flip angle by $B_1$, turns its axis by the transmit phase, and combines per-channel sensitivities with a static RF shim.**

  :::{dropdown} Show code and tests
  Code: `transmit_field`, {class}`~blochsim.sequence.ShimDefinition`. Tests: *channels in antiphase cancel*; *the field is the complex sum written out* (`test_transmit_array.py`).
  :::
- **Integrates a shaped pulse into the rotation it performs across the slice, or per voxel when its channel weights vary while it plays; a pulse selecting more than `NONSELECTIVE_THICKNESS_M` (20 mm) is taken at its centre rotation, a slab the encoding resolves.**

  :::{dropdown} Show code and tests
  Code: `integrate_slice_profile`, `transition_table`, `dynamic_pair`. Tests: *the slice shows up when the pulse selects one*; *a slab thicker than the threshold is profiled as its centre* (`test_exact_profile.py`); *the pair is what exponentiating each sample gives* (`test_dynamic_transmit.py`).
  :::
- **Plays a waveform sample by sample, with relaxation, precession and exchange between samples.**

  :::{dropdown} Show code and tests
  Code: {func}`~blochsim.sequence.SampledPulse`. Test: *truefisp matches the bloch mcconnell equations* (`test_sampled_pulses.py`).
  :::
- **Applies a voxel's off-resonance $B_0$ and a Lorentzian field spread of width $1/T_2'$ within it.**

  :::{dropdown} Show code and tests
  Code: `TissueProperties` (`b0_hz`, `t2_prime_ms`). Tests: *a gradient echo decays at t2 star*; *a spin echo is left exactly as it stands* (`test_static_spread.py`); *the unrefocused time reproduces what the states compute* (`test_unrefocused_time.py`).
  :::
- **Couples to the free water a semisolid pool, saturated through a super-Lorentzian lineshape, and up to four chemically exchanging pools with their own $T_1$, $T_2$ and chemical shift.**

  :::{dropdown} Show code and tests
  Code: `TissueProperties` (`bound_fraction`, `pool_b_fraction` to `pool_e_fraction`), `lineshape_table`. Tests: *the canonical saturation matches the literature number* (`test_bound_pool.py`); *exchange washes the beat out* (`test_exchange.py`); *fast exchange precesses at the population average shift* (`test_many_pools.py`).
  :::
- **Damps each order by diffusion and turns it through a flow phase, both weighted by its order, and replaces spins that leave the voxel with relaxed, unexcited ones.**

  :::{dropdown} Show code and tests
  Code: `TissueProperties` (`diffusion_um2_per_ms`, `velocity_m_per_s`). Tests: *a declared crusher actually damps* (`test_diffusion_kernels.py`); *flow actually moves the signal* (`test_flow_kernels.py`); *washout only shrinks the signal* (`test_washout_kernels.py`).
  :::

::::

## Division of responsibility

- **Gradient moments other than one per sequence.** Every unbalanced gradient winds one order, and diffusion and flow are scaled by one crusher moment, `crusher_dephasing_rad` across `voxel_size_m`. A bipolar pair or a velocity-encoding lobe has no representation.
- **Isochromat simulation.** A field distribution within the voxel is the Lorentzian $T_2'$ term on the samples, not a spatial ensemble.
- **Exchange between second pools.** Each exchanges with the free water alone, and the semisolid pool's $T_2$ takes one value per run.
- **Relaxation during a tabulated rotation.** A slice-profile or per-voxel rotation is a pure rotation; {func}`~blochsim.sequence.SampledPulse` is the route when relaxation during the pulse matters.

## Physics beyond $T_1$ and $T_2$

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

## Examples

- {doc}`../generated/autoexamples/01-framework/02-advanced-physics`: each tissue term added to a fingerprinting train in turn.
- {doc}`../generated/autoexamples/03-sequence-optimization/01-echo-train-design`: refocusing flip angles of a fast spin echo designed through its simulated echo train.
- {doc}`../generated/autoexamples/03-sequence-optimization/03-rf-pulse-design`: a slice-selective pulse designed through the Cayley–Klein rotation of its samples.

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
