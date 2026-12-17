# Kernels

Packed buffers of a {class}`~blochsim.sequence.SequenceDescription` and the
fused CPU and CUDA kernels that run them.

Related concepts: {doc}`../../explanations/epg`,
{doc}`../../explanations/derivatives`, {doc}`../../explanations/execution`.

## Event packing

The simulation kernels receive a packed sequence description: a time-ordered list of events with their parameters and action flags. BlochSim uses the same packed representation for Python layouts and compatible descriptions imported from Pulseq or MRD.

```{figure} /generated/figures/pipeline.png
:width: 100%
:alt: Operators to description to packed buffers to fused kernel to signal.

Python constructs or rebinds the packed structure (left); the compiled kernel evaluates it (right). The kernel receives tissue arrays and nine flat event arrays and processes the complete event stream within one dispatch.
```

The event arrays are `duration`, `kind`, `flip`, `phase`, `action`,
`output_index`, `shim_index`, `saturation` and `rf_frequency_hz`
(`EVENT_PARAMETERS` in `src/blochsim/sequence/_parameters.py`, the parameter
ABI shared by the dispatch, the C++ extension and the CUDA kernels).

### Events and action words

The supported event kinds are WAIT, RF and ADC. Gradient-induced configuration-state shifts [^2] and spoiling are associated with events via the `blochsim.sequence.EventAction` bit mask. `CRUSH_BEFORE` and `CRUSH_AFTER` apply the refocusing crushers, `SHIFT_AFTER` shifts by one order after a readout, and `SPOIL_AFTER` implements ideal spoiling. These actions are defined by the signal model rather than inferred from arbitrary gradient moments in a Pulseq file.

```{figure} /generated/figures/event_stream.png
:width: 100%
:alt: A timeline of RF, ADC and wait events for a four-echo refocused train.

A four-echo refocused train, as {meth}`~blochsim.Simulator.describe`
emits it. The crushers are carried by the refocusing pulses between them,
which is why `Refocusing` is one operator rather than three. The ADCs are
marked as echo centres, which is how a reconstruction selects samples without
counting events.
```

The operators (`Excitation`, `Refocusing`, `AdcSample`, `DephasingGradient`, `Spoil`,
`Delay` and the readout modules built from them) emit exactly this
vocabulary, so a module written outside the package -- a T2 preparation, an
MT saturation, a shaped pulse -- reaches the kernels unchanged.

### Value rebinding

```{figure} /generated/figures/binding.png
:width: 100%
:alt: The packed buffers, with the four that change per call marked.

What a call with different numbers rebuilds when the structure is resolved.
```

Protocol values are often mapped affinely into packed event parameters: for example degrees are converted to radians and timestamps accumulate multiples of an echo spacing. The binder attempts to represent each duration, flip angle and phase as an offset plus a scaled value from one argument. Two forward-mode passes recover the scale and source index, using a unit tangent and a tangent of consecutive integers. Subsequent calls can then update the buffers using array operations. Sample times are obtained from the cumulative durations.

The map is rejected if the recovered indices are nonintegers or if its predictions fail verification against a separate fresh packing (`src/blochsim/_model/_binding.py`). Rejected bindings are cached; `repetitions="auto"` also precludes reuse of a fixed packed structure.

## Per-voxel state

```{figure} /generated/figures/state_memory.png
:width: 100%
:alt: The three state families over eight orders, and the memory that costs per voxel.

One voxel's state, and its memory as more orders are carried. In complex64, a
voxel at 20 orders is 480 bytes, so a million-voxel volume requires about 480 MB just for these states. The simulation also needs buffers for tissue, events, samples and, when requested, derivatives.
```

The state of a voxel is the three families $F^+_k$, $F^-_k$ and $Z_k$ over
the orders it carries. `states=` on a simulator, or `nstates=` on the lower-level engine, sets the order count. Left unset, it is one more than the winding the description
declares -- every `CRUSH_BEFORE`, `CRUSH_AFTER` and `SHIFT_AFTER` over every
repetition -- clamped to between 8 and 64.

## Fused kernel

```{figure} /generated/figures/fusion.png
:width: 100%
:alt: A launch per event crossing memory each time, against one fused launch.

A tensor-based EPG implementation may launch separate operations for every sequence event and transfer its state through global memory repeatedly. Fusing the event loop reduces those intermediate transfers. The CUDA implementation retains state in registers or shared memory where possible, and parallelizes the event evaluation across voxels.
```

The CPU kernels are a threaded C++ extension (`_epg_cpu.cpp`, `_perk_cpu.cpp`)
over a worker pool that outlives the calls (`_threads.hpp`). The CUDA kernels
are compiled ahead of time (`_gpu.cu`, `_epg_kernels.hpp`, `_pools_kernels.hpp`),
with a block of threads per program. Both kernel implementations provide the simulation, supported derivative modes, real-subspace specialization and pool models. Their agreement is checked numerically to float32 precision.
On Linux the same CUDA kernels are also compiled for the host (`_gpu_host`),
which is how the suite checks them without a card.

The train-design kernels (`_trains_cpu.cpp`, behind `blochsim.trains`) are a
third extension on the same worker pool. They invert a CPMG train for a
prescribed echo signal in double precision, on the host only, and share the
real-subspace shift and rotation with the simulation kernels
(`_real_subspace.hpp`), which use them at float.

### Layouts and compiles

The EPG kernels on a card are written for their layouts (`_layout.hpp`). A
layout is what is compiled: the pool count, how a pulse is formed, whether the
tissue has per-voxel maps, how many problems a thread holds, and whether
there is one train. Every other switch is read at run time and steers whole
blocks once per event, so one compile serves every combination of them. The
loops are written once over a number type (`_layout_numbers.hpp`): at `float`
they are the forward simulation, at `num::Dual` the Jacobian-vector product.
The adjoints keep the state every few events on the forward sweep and replay
each stretch from it on the reverse sweep. A launch whose rows fit a warp runs
a layout kernel ahead of any tile kernel.

### Limits

- **1024 threads per block.** A tile holds one state order per thread, so an
  EPG launch with more than 1024 orders, or a pooled one whose orders times
  pools pass 1024, is refused with the kernel's name. A thread holds
  `Y_LANES` problems in registers (`_lanes.hpp`), so one read of each event
  serves all of them.
- **32-bit indexing.** The EPG kernels index with `bsk::index_t`, a 32-bit
  integer (`_tile.hpp`). An offset that can pass $2^{31}$ is cast to 64 bits
  where it is formed, and the launcher refuses an integer argument that does
  not fit rather than truncating it.

## Declared terms

Optional tissue terms can be excluded or simplified when they are absent or have neutral scalar values. The simulation determines the kernel configuration from the property fields and supplied inputs. In particular, off-resonance, diffusion, flow and transmit terms can require different calculations, and additional pools require coupled relaxation and exchange.

```{figure} /generated/figures/declared_physics.png
:width: 100%
:alt: Run time of the same schedule with off-resonance and with diffusion declared.

The same fingerprinting schedule over the same voxels, with more physics
declared each time, measured on the machine that built this page. A second
pool is not a term on top of these: it selects a different kernel, with a
coupled relaxation-exchange operator [^1] in place of the two scalar factors.
```

## Real-subspace path

For suitable sequences with a common RF phase (possibly reversed by 180°), negligible off-resonance, no transmit phase variation or flow and hard pulses, the configuration states can be confined to a one-dimensional complex subspace. The real-subspace kernel represents this evolution using real arithmetic. Opposite RF phases can be encoded as signed flip angles, and a 180° receiver phase shift as a sign change. These transformations preserve the evolution and its derivatives.

```{figure} /generated/figures/real_subspace.png
:width: 100%
:alt: A state trajectory on a line against one filling the plane, and the run times of each.

Left, the recorded state in the two cases. Right, the same 64-echo train over
the same voxels with the excitation in phase with the refocusing pulses, a
quarter turn from them, and in phase with off-resonance declared. Only the
first is confined to the axis.
```

The test is made per run (`real_subspace_axis` in
`src/blochsim/sequence/_accelerators.py`), and skipped for a problem too small
to repay it (`detection` in `_calibration.py`). It refuses three arrangements
that look real and are not: off-resonance, which is refocused at the echo
centres but not between them; an excitation a quarter turn from the refocusing
pulses, whose samples are real while the states fill the plane; and a shaped
pulse, whose rotation axis has a component along $z$. A train alternating
between quarter-turn phases leaves the axis and runs the complex kernel. On the
host, the real-subspace kernels run blocks of eight trains in SIMD lanes
(`REAL_LANES`); `BLOCHSIM_REAL_SCALAR=1` routes them through the
one-train-at-a-time kernels instead.

## Pulses

The default RF events are instantaneous rotations. A shaped pulse can be integrated into a transition table over slice position and effective flip angle [^3], evaluated by cubic Hermite interpolation. The transmit scaling multiplies the nominal flip angle and the RF phase factors out. Supply a shaped RF definition with `pulse=` and request spatial averaging with `across_slice=` (see {doc}`epg`).

## Verification against closed forms

Where a sequence has an analytic steady state, the state machine reproduces
it. Where it does not, each operator still has a closed form, and the tests
under `tests/epg/` pin the shift, the RF rotation, relaxation, diffusion, flow,
spoiling and the two- and three-pool longitudinal steps against expressions
written out in the test.

```{figure} /generated/figures/closed_form_agreement.png
:width: 100%
:alt: The simulated spoiled steady state over the Ernst curve, and the difference between them.

A spoiled gradient echo played out event by event, against the Ernst
expression shipped as a closed-form simulator. They agree to float32
round-off over the flip angles that matter. The residual at the smallest
angles is the approach to steady state: recovery is slow enough there that 300
repetitions have not reached the state the closed form gives.
```

A change to the physics brings a check of the same kind.

## Scope of the kernels

- **Gradient waveforms.** The configuration-order model uses one reference crusher moment for a sequence. It does not represent arbitrary per-event gradient waveforms, independent bipolar moments or a general $b$-tensor.
- **Intravoxel off-resonance.** The simulator accepts a mean voxel off-resonance and, for supported regular dephasing schedules, a Lorentzian intravoxel broadening parameter $T_2'$. Arbitrary spatial field distributions are not represented.
- **Exchange topology.** Free water, up to four secondary exchanging pools and a semisolid pool are supported. Each secondary pool exchanges only with the primary water pool, and the pool fractions cannot exceed the available voxel magnetization.

See {doc}`capabilities` for additional limits of execution and differentiation.

## References

[^1]: Malik, S. J., Teixeira, R. P. A. G., Hajnal, J. V., "Extended phase
    graph formalism for systems with magnetization transfer and exchange",
    Magnetic Resonance in Medicine 80.2 (2018), pp. 767-779.
    https://doi.org/10.1002/mrm.27040

[^2]: Weigel, M., "Extended phase graphs: dephasing, RF pulses, and echoes -
    pure and simple", Journal of Magnetic Resonance Imaging 41.2 (2015),
    pp. 266-295. https://doi.org/10.1002/jmri.24619

[^3]: Guenthner, C., Amthor, T., Doneva, M., Kozerke, S., "A unifying view on
    extended phase graphs and Bloch simulations for quantitative MRI",
    Scientific Reports 11 (2021), 21289.
    https://doi.org/10.1038/s41598-021-00233-6
