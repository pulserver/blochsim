# Extended phase graphs: operators

The configuration-state operators blochsim's kernels implement, and how each tissue term enters. Formalism: {doc}`../../explanations/epg`. Packing and kernels: {doc}`kernels`. The notation is Weigel's review [^2].

## RF pulses

A hard pulse's flip angle is the prescribed one times the voxel's $B_1$
(`b1`), and the phase is the event's plus the voxel's transmit phase
(`b1_phase_rad`). An inversion is scaled by `inversion_efficiency`.

### Transmit arrays

With several transmit channels the field in a voxel is
$B_1(v, s) = \sum_c S_c(v)\, w_c(s)$ for channel sensitivities $S_c$ and the
complex weights $w_c$ of shim $s$. When every channel plays the same waveform
(static parallel transmit) the spatial factor leaves the pulse integral, and
the rotation is a flip of $|B_1|$ times the nominal one about an axis at
$\arg B_1$. The combination is a complex sum, done before the kernels, so a
gradient reaches the sensitivities and the weights by autograd. Two channels
in antiphase leave the voxel untouched; summing magnitudes and phases
separately would not.

### Integrated rotation

A shaped pulse under a slice-select gradient acts on a spin off the slice
centre about an axis that is neither transverse nor the same everywhere. Its
rotation is the Cayley–Klein pair $(a, b)$, integrated from the waveform ahead
of time and tabulated over slice position and effective flip angle:

- Flip angle and $B_1$ enter only through their product, since only the
  transverse part of the effective field $(\omega_1(t)\, s, 0, \gamma G z)$
  carries the scaling $s$. 180° at $B_1 = 0.7$ is the rotation of 126° at
  $B_1 = 1$.
- The RF phase factors out: turning the pulse by $\varphi$ is
  $b \rightarrow b\, e^{-i\varphi}$, so the table is built at zero phase.

64 flip-angle knots, read by cubic Hermite interpolation with the slope stored
beside each, carry a windowed sinc to about $10^{-8}$. Positions are in slice
thicknesses, the passband being $[-0.5, 0.5]$, and the off-resonance a
position adds is the definition's `bandwidth_hz` times the position. A
definition with no bandwidth selects nothing and is the same at every
position.

The RF definition chooses the mode (`RfMode`). A rectangle with no bandwidth
is `INSTANT`, since integrating it lands exactly on the hard pulse, and a
tabulated one read between knots would not. Any other single-channel
definition is `PROFILED`, and a definition with one waveform per channel is
`DYNAMIC`. A profiled pulse is integrated at the slice centre unless
`across_slice` gives positions, in which case the signal is the mean over
them.

### Pulse offset

An event's frequency is where the scanner plays the pulse; what acts on the
voxel is its offset from the voxel's spins. Under a slice-select gradient $G$
the voxel sits at the description's `slice_position_m` where it states one,
and otherwise in the slice the first excitation stating a gradient selects,
$z = f_\text{exc} / G_\text{exc}$. A pulse played at $f$ under $G$ is
$f - G z$ off it; a pulse stating no gradient is $f$ off it. Both the free
water's rotation and the semisolid pool's lineshape read this offset.

The rotation integrates the envelope with the phase ramp
$e^{-2\pi i \Delta f (t - t_\text{mid})}$, from the middle of the pulse where
the event sits, so the event's phase is the phase there and
{func}`~blochsim.sequence.SampledPulse` plays the same pulse the same way. A table is
built per shape and offset. A rectangle played off resonance is tabulated
too: it turns about a field tilted towards $z$, by the Rabi formula, and well past
its bandwidth by little more than the Bloch–Siegert phase. A selective pulse
played $\Delta f$ off is the same pulse selecting the slice
$\Delta f / \mathrm{BW}$ thicknesses away, which is how the other slices of
a multi-slice sequence leave the simulated one alone. A sequence that drives a
pulse past the table's flip range without asking for one has the range
extended by whole turns, with room for $B_1$ to scale the largest flip by half
as much again. The ideal pulse of `ideal_rf_definition` has no duration, so
its rotation ignores the offset.

The handlers a description is replayed through take no gradient, so they are
handed the offset rather than the frequency, which keeps the voxel in its
slice.

This is the hybrid Bloch–EPG treatment of Guenthner et al. [^4]. A tabulated
pair is a pure rotation: relaxation, precession and exchange during the pulse
are not in it. {func}`~blochsim.sequence.SampledPulse` plays the waveform as one hard
pulse per sample with free precession between them instead, which is second
order in the dwell.

### Per-voxel rotation

A pulse whose channel weights vary while it plays (kT-points, spokes) does not
factor into a flip and a phase: its effect on a voxel is a rotation about an
arbitrary axis. It is integrated per voxel from the voxel's own sensitivities,
and, with positions, per slice position too. A static shim beside a dynamic
pulse is refused.

## Gradients

The event action word (`EventAction`) says which shifts the sequence makes:
`CRUSH_BEFORE` and `CRUSH_AFTER` around a refocusing pulse, `SHIFT_AFTER`
after a readout. `SPOIL_AFTER` sets every transverse order to zero instead,
the ideal spoiling a spoiled gradient echo assumes of its spoiler and RF phase
cycling together. Every shift is one order: the sequence has one crusher
moment, `crusher_dephasing_rad` across `voxel_size_m`, which is what diffusion
and flow are scaled by.

## Relaxation and recovery

Relaxation times enter as rates $1000 / T$; a non-positive time is clamped to
a small positive value, so a voxel of zeros in a measured map gives no signal
rather than NaN.

## Truncation

The orders carried are `states` on a {class}`~blochsim.Simulator` and `nstates` on `EpgEngine.simulate`; a simulator refuses `nstates`. Left unset, the count is
$\max(8, \min(64, 1 + n_\mathrm{rep} n_\mathrm{shift}))$ for $n_\mathrm{rep}$
repetitions of $n_\mathrm{shift}$ shift actions each.

## Off-resonance and field spread

$B_0$ (`b0_hz`) precesses the transverse states by $-2\pi B_0 \Delta t$ over
each interval, in the frame the pulses define. $T_2'$ (`t2_prime_ms`) is a
Lorentzian population of frequencies of half-width $1/T_2'$ in angular
frequency, whose average over the voxel is $e^{-|\tau|/T_2'}$ in the time
$\tau$ a sample has gone unrefocused. A configuration order carries the
winding a state has been through but not the elapsed time, so the spread
cannot be carried by the states.

Where the dephasing order advances at one steady rate -- every stretch between
two pulses whose transverse states survive winds the same orders in the same
time -- the order also stands for time, and both terms are applied to the
samples as one complex factor
$e^{-|\tau|/T_2'}\, e^{-2\pi i B_0 \tau}$ with the signed unrefocused time
$\tau$ the packing keeps. A gradient echo then decays at $T_2^*$, a spin echo
is left at $T_2$, and the decay grows and recovers either side of each echo.
A semisolid pool reads $B_0$ inside the kernels, in its lineshape, so with one
$B_0$ stays in the states and only the spread is applied to the samples.
A balanced train, which keeps its coherences unwound across a pulse, and a
train whose repetitions last unlike, do not wind at one rate: $B_0$ is then
carried through the states, and a $T_2'$ is refused.

## Second pools

The semisolid pool and the chemically exchanging pools are the extensions of
Malik et al. [^3], counted as in BART's Bloch–McConnell model: the free water,
up to four exchanging pools (`pool_b` to `pool_e`), and a semisolid pool. Each
second pool exchanges with the free water and not with another, and the
fractions share the voxel, so they cannot sum past one. A pool's fraction is
the gate on it: at zero it is left out of the kernels.

### Semisolid pool

The bound pool (`bound_fraction`, `bound_exchange_hz`, `t1_bound_ms`) has no
transverse magnetization. $F^\pm$ stay single-pool; $Z$ becomes a 2-vector
with $Z \leftarrow \mathbf{E}_1 Z$ and
$\mathbf{E}_1 = \exp\{(\mathbf{K} - \operatorname{diag}(R_1))\,\Delta t\}$,
taken in closed form: for a 2x2 generator $\mathbf{L}$, with
$\tau = \operatorname{tr}\mathbf{L}/2$, $d^2 = \tau^2 - \det\mathbf{L}$,

$$
e^{\mathbf{L}} = e^{\tau}\left[\cosh d\,\mathbf{I} + \frac{\sinh d}{d}(\mathbf{L} - \tau\mathbf{I})\right],
$$

and $d^2$ is a sum of non-negative terms, so no complex branch arises.

RF saturates the pool at a rate set by the pulse power and the absorption
lineshape at the pulse's offset from the voxel (see *Pulse offset*) less the
voxel's $B_0$. The lineshape is the super-Lorentzian,

$$
G(\Delta f) = \int_0^1 \sqrt{2/\pi}\, \frac{T_{2b}}{|3u^2 - 1|}
\exp\!\left[-2\left(\frac{2\pi\,\Delta f\, T_{2b}}{3u^2 - 1}\right)^2\right] \mathrm{d}u ,
$$

with $T_{2b}$ the tissue's `t2_bound_ms` (12 µs unless given), tabulated over
$|\Delta f|$ and read by cubic Hermite interpolation. The table is one per run,
so $T_{2b}$ takes one value across the voxels and carries no derivative. Inside a cutoff near resonance, where the
integral diverges, the table is filled by a spline mirrored about resonance,
which keeps it even and its slope zero there. What a pulse deposits per unit of
flip angle squared, $-\pi \gamma^2 B_{1,\mathrm{rms}}^2 \tau$, is a property of
its shape.

The read at the pulse's offset is the carrier read: it puts all of the pulse's
power at the frequency the pulse is played at. The absorption is
$\pi\gamma^2 \int |B_1(\nu)|^2 G(\Delta f + \nu - B_0)\,\mathrm{d}\nu$, which
the carrier read equals while the spectrum is narrow against $G$. Under
`lineshape="spectral"` a shaped pulse whose spectrum is wide -- whose average
of $G$ over its power spectrum parts from the carrier read by more than 1% at
an offset the sequence plays it at -- is read across its spectrum instead. The
average, $\int P(\nu)\, G(x + \nu)\,\mathrm{d}\nu / \int P$ over the pulse's
whole energy, is tabulated for that shape as a stretch of the same table past
the carrier read, around an origin of its own, and the pulse's events are
played at that origin plus their offset. Every kernel then reads it as it reads
the carrier table, with its slope in $B_0$, and nothing a kernel takes changes
shape. A multiband pulse is the case this is for; a shape whose bands leave
it no area at the carrier has no flip angle to drive and is refused.

```{figure} /generated/figures/two_pool.png
:width: 100%
:alt: A fingerprinting trajectory with and without a bound pool, and its derivative.

Left, a fingerprinting trajectory on white matter with and without a bound
pool holding 12% of the magnetization. Right, the derivative of the signal
with respect to the bound fraction.
```

### Chemically exchanging pools

An exchanging pool (`pool_b_fraction`, `pool_b_exchange_hz`, `t1_pool_b_ms`,
`t2_pool_b_ms`, `pool_b_shift_hz`) carries transverse states and sits at its
own chemical shift from the free water, which sits at $B_0$. The transverse
step for one such pool is the 2x2
$\exp\{(\mathbf{K} - \operatorname{diag}(R_2) - 2\pi i \operatorname{diag}(\Delta f))\,\Delta t\}$,
by the same closed form with complex entries; $\cosh d$ and $\sinh d / d$ are
even in $d$, so the branch of the square root does not reach the result. A
pulse rotates both pools alike, and the ADC reads the sum over pools.

With the semisolid pool and one exchanging pool, only $Z$ sees all three, and
its 3x3 exponential is formed in closed form in double precision: its
eigenvalues are real and non-positive by detailed balance, and float32 loses
accuracy like the square of the interval. With more than one exchanging pool,
the relaxation and exchange operators are tabulated per voxel and per interval
length.

## Diffusion

Over an interval a state at order $k$ accumulates a b-factor weighted by
$k^2$ while longitudinal and by $k^2 + k + 1/3$ while transverse [^2]. The
rate is $D\,(\phi / L)^2$ for the crusher dephasing $\phi$
(`crusher_dephasing_rad`) across a voxel of $L$ (`voxel_size_m`), so $D$ in
µm²/ms enters as $10^{-9}$ m²/s. The longitudinal order zero is not damped;
the transverse order zero is, with weight 1/3. A dephasing of zero leaves the
term out.

```{figure} /generated/figures/diffusion.png
:width: 100%
:alt: The b-factor weight per configuration order, and the diffusion attenuation of an echo train.

Left, the weight one interval gives each order. Right, a 120° train between
crushers winding 20 turns across a 1 mm voxel at two diffusion coefficients,
relative to the same train without diffusion.
```

## Flow and washout

A velocity $v$ (`velocity_m_per_s`) drives two terms through different
geometry. Flow dephasing turns a longitudinal state at order $k$ through
$-k\,(\phi/L)\,v\,\Delta t$ over an interval, and a transverse one through
$-(k + 1/2)\,(\phi/L)\,v\,\Delta t$, half an order further along the
gradient; it needs the crusher dephasing, and leaves $\tilde Z(0)$ alone. Washout replaces the voxel's spins at the
rate $|v| / L$ whether or not a gradient plays, with spins that are relaxed
and unexcited, which is an affine map of the shape longitudinal recovery has,
and enters as a scaling of the relaxation factors. A voxel that turns over
within one interval is clamped. Without `voxel_size_m` neither term acts.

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
