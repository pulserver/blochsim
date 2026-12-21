# Extended phase graphs: operators

This page documents the configuration-state operators implemented by the simulation kernels and their tissue parameters. See {doc}`../explanations/epg` for the formalism and {doc}`kernels` for the packed representation. The notation follows Weigel [^2].

## RF pulses

For an instantaneous RF pulse, the nominal flip angle is multiplied by the
voxel's relative transmit field $B_1$ (`b1`). The effective RF phase is the
sum of the event phase and the voxel's transmit phase (`b1_phase_rad`).
Inversion also incorporates `inversion_efficiency`.

### Transmit arrays

For a static transmit shim $s$, the effective field in voxel $v$ is

$$
B_1(v,s)=\sum_c S_c(v)\,w_c(s),
$$

where $S_c$ and $w_c$ are the complex sensitivity and shim weight of channel $c$. When every channel transmits the same waveform, the field factor separates from the waveform. Its magnitude scales the nominal flip angle, and its argument adds to the RF phase. BlochSim evaluates the complex weighted sum outside the fused kernels, permitting autograd to differentiate sensitivities and shim weights.

### Integrated rotation

For a shaped RF pulse applied with a slice-select gradient, the rotation axis
varies with position across the slice and need not lie in the transverse plane.
The waveform is integrated to obtain its Cayley–Klein coefficients $(a,b)$,
which are tabulated over slice position and effective flip angle:

- Flip angle and $B_1$ enter only through their product, since only the
  transverse part of the effective field $(\omega_1(t)\, s, 0, \gamma G z)$
  is scaled by $s$. A nominal 180° pulse at $B_1 = 0.7$ is equivalent to
  a nominal 126° pulse at $B_1 = 1$ for the same waveform.
- The RF phase factors out: turning the pulse by $\varphi$ is
  $b \rightarrow b\, e^{-i\varphi}$, so the table is built at zero phase.

The default transition table uses 64 flip-angle knots and cubic Hermite interpolation with tabulated derivatives. Accuracy depends on the pulse and flip-angle range; assess convergence for other waveforms. Slice positions are specified relative to the nominal slice thickness (passband $[-0.5,0.5]$), and the corresponding frequency offset is the position multiplied by the definition's `bandwidth_hz`. A non-selective definition has zero bandwidth and no positional variation from slice selection.

The RF definition selects the `RfMode`: a non-selective rectangular hard pulse is `INSTANT`; other single-channel RF waveforms are `PROFILED`; independently varying channel waveforms are `DYNAMIC`. Profiled pulses are evaluated at the slice centre by default or averaged over the common spatial positions requested by RF operators. Finite-duration off-resonant rectangular pulses use an integrated rotation rather than the instantaneous approximation.

### Pulse offset

For an RF event with carrier $f$, the local offset depends on the position selected by the gradient. Under a slice-select gradient of $G$ Hz/m, use the description's `slice_position_m`, or infer the position from the first selective excitation as $z=f_\text{exc}/G_\text{exc}$. The effective offset of the pulse is $\Delta f=f-Gz$, or $f$ for an unselected pulse.

The rotation is computed with an envelope phase ramp $e^{-2\pi i \Delta f(t-t_\text{mid})}$, referenced to the pulse centre. This ensures consistency with the event's phase convention and {class}`~blochsim.operators.SampledRFPulse`. Transition tables are computed for each shape and offset; finite rectangular pulses also require integration when off resonance. For a selective pulse, changing the carrier shifts the slice response by $\Delta f/\mathrm{BW}$ in units of slice thickness. The table extends its flip-angle domain when necessary to accommodate the nominal angles and transmit scaling. An ideal instantaneous RF definition does not model frequency selectivity.

This is the hybrid Bloch–EPG approach of Guenthner et al. [^4]. A tabulated Cayley–Klein rotation neglects relaxation and exchange during the pulse itself, while {class}`~blochsim.operators.SampledRFPulse` approximates the waveform by hard rotations and intervening free-evolution steps.

### Per-voxel rotation

A pulse with time-dependent channel weights does not factor into a common waveform, flip and phase. BlochSim computes its rotation per voxel using that voxel's channel sensitivities and, for integrated slice profiles, at the selected slice positions. A dynamic pulse cannot be combined with a static shim.

## Gradients

The `EventAction` flags specify EPG shifts: `CRUSH_BEFORE` and `CRUSH_AFTER` around refocusing, and `SHIFT_AFTER` after readout. `SPOIL_AFTER` instead sets all transverse states to zero, representing ideal spoiling. Each shift is one configuration order; the physical reference moment for diffusion and flow is defined by `crusher_dephasing_rad` across `voxel_size_m`.

## Relaxation and recovery

The kernels express relaxation rates in s$^{-1}$ as $1000/T$ for $T$ in milliseconds. Non-positive relaxation times are clamped to a small positive value to avoid undefined rates for invalid or background voxels.

## Truncation

The number of configuration orders is specified by `states` on a
{class}`~blochsim.EPGModel` and by `nstates` on the internal `EpgEngine.simulate`. The
simulator does not accept `nstates`. If unspecified, the count is
$\max(8, \min(64, 1 + n_\mathrm{rep} n_\mathrm{shift}))$ for $n_\mathrm{rep}$
repetitions of $n_\mathrm{shift}$ shift actions each.

## Off-resonance and field spread

$B_0$ (`b0_hz`) produces transverse precession of $-2\pi B_0\Delta t$ in radians over an interval of $\Delta t$ seconds in the frame used by the pulse operators. $T_2'$ (`t2_prime_ms`) represents reversible dephasing from a Lorentzian distribution of off-resonance frequencies with angular-frequency half-width $1/T_2'$ ($T_2'$ in seconds). The spatially averaged signal is attenuated by $e^{-|\tau|/T_2'}$, where $\tau$ is the signed time over which static dephasing has not refocused.

If the sequence has a regular dephasing schedule, the packed events retain the unrefocused time and the samples can be multiplied by

$$
e^{-|\tau|/T_2'}\,e^{-2\pi i B_0\tau}.
$$

In this case gradient echoes contain the additional $T_2'$ decay, while static off-resonance refocuses at a spin echo. With a semisolid pool, $B_0$ must also enter the absorption lineshape in the kernels; only the static broadening is applied to the sampled signal. For event schedules that do not admit the required time-order relation (including balanced trains that retain transverse coherence through the pulse), the kernels propagate $B_0$ during each interval and reject $T_2'$.

## Second pools

The EPG-X pool extensions follow Malik et al. [^3]. The model includes free water, up to four chemically exchanging pools (`pool_b` to `pool_e`) and a semisolid pool. Each secondary pool exchanges with the primary water pool only. Pool fractions are nonnegative and their sum must not exceed unity; a zero fraction disables the corresponding pool.

### Semisolid pool

The bound pool (`bound_fraction`, `bound_exchange_hz`, `t1_bound_ms`) has no
transverse magnetization. $F^\pm$ stay single-pool; the longitudinal state becomes a two-component vector. Its homogeneous propagation operator is
$\mathbf{E}_1 = \exp\{(\mathbf{K} - \operatorname{diag}(R_1))\,\Delta t\}$,
taken in closed form: for a 2x2 generator $\mathbf{L}$, with
$\tau = \operatorname{tr}\mathbf{L}/2$, $d^2 = \tau^2 - \det\mathbf{L}$,

$$
e^{\mathbf{L}} = e^{\tau}\left[\cosh d\,\mathbf{I} + \frac{\sinh d}{d}(\mathbf{L} - \tau\mathbf{I})\right],
$$

where $\mathbf L$ includes the interval duration for this exponential. For relaxation with detailed balance, the longitudinal generator gives real eigenvalues. The equilibrium recovery term is added for order zero.

RF saturates the pool at a rate set by the pulse power and the absorption
lineshape at the pulse's offset from the voxel (see *Pulse offset*) less the
voxel's $B_0$. The lineshape is the super-Lorentzian,

$$
G(\Delta f) = \int_0^1 \sqrt{2/\pi}\, \frac{T_{2b}}{|3u^2 - 1|}
\exp\!\left[-2\left(\frac{2\pi\,\Delta f\, T_{2b}}{3u^2 - 1}\right)^2\right] \mathrm{d}u ,
$$

with $T_{2b}$ the tissue's `t2_bound_ms` (12 µs unless given), tabulated over
$|\Delta f|$ and read by cubic Hermite interpolation. One table is constructed per simulation, so $T_{2b}$ is a shared scalar
and derivatives with respect to it are unsupported. Inside a cutoff near resonance, where the
integral diverges, the table is filled by a spline mirrored about resonance,
which keeps it even and its slope zero there. For a fixed normalized waveform shape, RF energy is proportional to the squared nominal flip angle; the semisolid attenuation exponent is proportional to $-\pi\gamma^2 B_{1,\mathrm{rms}}^2\tau G(\Delta f)$. Use consistent units (angular gyromagnetic ratio, magnetic field, seconds and lineshape).

The default carrier approximation evaluates the absorption lineshape at the effective RF carrier, accounting for the voxel's $B_0$. For a shaped pulse with appreciable spectral width, the absorption is instead proportional to

$$
\pi\gamma^2\int |B_1(\nu)|^2G(\Delta f+\nu-B_0)\,\mathrm{d}\nu.
$$

With `spectral_absorption=True` on an RF operator, BlochSim uses this spectrum-weighted lineshape when it differs from the carrier approximation by more than 1% at the tested sequence offsets. It tabulates the energy-normalized lineshape and its derivative for that RF shape, and uses the same lookup interface as for the carrier approximation. This is relevant, for example, to multiband RF waveforms. Shapes with zero area at their carrier cannot be parameterized by the nominal flip angle used here.

```{figure} /generated/figures/two_pool.png
:width: 100%
:alt: A fingerprinting trajectory with and without a bound pool, and its derivative.

Left, a fingerprinting trajectory on white matter with and without a bound
pool holding 12% of the magnetization. Right, the derivative of the signal
with respect to the bound fraction.
```

### Chemically exchanging pools

A secondary exchanging pool (`pool_b_fraction`, `pool_b_exchange_hz`,
`t1_pool_b_ms`, `t2_pool_b_ms`, `pool_b_shift_hz`) has transverse states
and a chemical shift relative to free water. The free-water frequency offset
is $B_0$. Transverse evolution for two coupled pools is the 2×2 matrix exponential
$\exp\{(\mathbf{K} - \operatorname{diag}(R_2) - 2\pi i \operatorname{diag}(\Delta f))\,\Delta t\}$,
by the same closed form with complex entries; $\cosh d$ and $\sinh d / d$ are
even in $d$, so the result is independent of the square-root branch. RF
rotations apply equally to both pools, and the ADC records their summed signal.

For one exchanging free pool and a semisolid pool, the longitudinal step couples all three pools. The kernels compute the 3×3 exponential in double precision to avoid loss of accuracy. With additional exchanging pools, the relaxation and exchange matrices are tabulated per voxel and interval length.

## Diffusion

In the implemented regular-gradient EPG model, an interval contributes a diffusion exponent with configuration-order weighting $k^2$ for a longitudinal state and $k^2+k+1/3$ for a transverse state [^2]. The rate scale is $D(\phi/L)^2$, where $\phi$ is the crusher phase across voxel length $L$. The input $D$ in µm²/ms is converted to m²/s by multiplying by $10^{-9}$. The longitudinal order-zero state is unaffected by this diffusion term, while the transverse zero-order term has a weight of $1/3$. A zero reference moment disables diffusion attenuation; this is not a general diffusion weighting calculation from arbitrary waveforms.

```{figure} /generated/figures/diffusion.png
:width: 100%
:alt: The b-factor weight per configuration order, and the diffusion attenuation of an echo train.

Left: diffusion weighting for each configuration order over one interval.
Right: relative echo amplitudes for a 120° refocusing train with a reference
crusher dephasing of 20 cycles across a 1 mm voxel, for two diffusion
coefficients compared with no diffusion.
```

## Flow and washout

A velocity $v$ (`velocity_m_per_s`) produces two effects. In the regular-gradient model, flow adds the phase $-k(\phi/L)v\Delta t$ to a longitudinal state and $-(k+1/2)(\phi/L)v\Delta t$ to a transverse state over interval $\Delta t$. The flow phase requires a nonzero reference moment and known voxel length.

Washout is modelled separately as replacement by relaxed equilibrium spins at a rate $|v|/L$, independent of the gradient. This scales the surviving magnetization and adds a recovery term; replacement is clamped when the entire voxel would turn over in one interval. A voxel length is required for either term.

## References

[^2]: Weigel M. Extended phase graphs: dephasing, RF pulses, and echoes - pure
    and simple. J Magn Reson Imaging 2015;41(2):266-295.
    https://doi.org/10.1002/jmri.24619

[^3]: Malik SJ, Teixeira RPAG, Hajnal JV. Extended phase graph formalism for
    systems with magnetization transfer and exchange. Magn Reson Med
    2018;80(2):767-779. https://doi.org/10.1002/mrm.27040

[^4]: Guenthner C, Amthor T, Doneva M, Kozerke S. A unifying view on extended
    phase graphs and Bloch simulations for quantitative MRI. Sci Rep
    2021;11:21289. https://doi.org/10.1038/s41598-021-00233-6
