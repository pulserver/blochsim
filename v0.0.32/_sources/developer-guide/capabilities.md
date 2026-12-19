# Capabilities and limits

Implemented capabilities, reference tests and model limitations.

## Signal model

### Capabilities

::::{container} capabilities

- **Constructs a sequence from the tissue-property declaration, operator handlers and `layout` method of a simulator subclass.**

  :::{dropdown} Show code and tests
  Code: {class}`~blochsim.SignalModel`. Tests: *a protocol with no layout says so*; *a trigger table defaults to the bare operators* (`test_state_machine.py`).
  :::
- **Composes consecutive operators using `@`.**

  :::{dropdown} Show code and tests
  Code: `SequenceModule.__matmul__`. Test: *a bare operator follows the one before it* (`test_operators.py`).
  :::
- **Takes the sequence parameters at construction, and lets a call override them.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.SignalModel.bind`. Test: *the protocol may be overridden per call* (`test_state_machine.py`).
  :::
- **Returns the description the layout produced, with the timestamp of every event.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.SignalModel.describe`. Test: *the repetition lasts as long as the operators do* (`test_description_helper.py`).
  :::
- **Simulates a description read from a Pulseq file or an MRD stream, skipping the layout.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.SignalModel.from_pulseq`, {meth}`~blochsim.SignalModel.from_description`. Tests: *a description handed over whole skips the layout* (`test_state_machine.py`); *the steady state is the spoiled gradient echo closed form* (`test_pulseq_reader.py`).
  :::
- **Simulates an imported description using the selected simulator's operators, which specify gradient dephasing and spoiling.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.SignalModel.from_description`. Test: *which simulator reads a stream is what decides the dephasing* (`test_state_machine.py`).
  :::
- **Accepts array-valued tissue properties and specializes the calculation for the declared physics.**

  :::{dropdown} Show code and tests
  Code: `blochsim/_model/_state_machine.py`. Tests: *a property the model does not declare stays out of the kernel*; *a declared property given a map reaches the kernel* (`test_signal_model.py`).
  :::
- **Accepts a closed form (`evaluate`) in place of a layout, with the same batching and derivatives.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.SignalModel.evaluate`. Test: *a closed form travels the same way* (`test_array_backends.py`).
  :::
- **Returns the signal in the array library it was given: NumPy, CuPy or PyTorch.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.SignalModel.__call__`. Test: *the signal comes back in the library it was asked in* (`test_array_backends.py`).
  :::

::::

### Limits

- **Gradient waveforms and spatial encoding**, which belong to sequence design tools such as pypulseqpp. An event dephases by whole configuration orders.
- **The reconstruction encoding**, which a model-based reconstruction takes from mri-nufft or bartorch.
- **Safety checks** on gradients, PNS or SAR.

## Extended phase graphs

### Capabilities

::::{container} capabilities

- **Carries the states $F^+_k$, $F^-_k$ and $Z_k$ up to the order set by `states`.**

  :::{dropdown} Show code and tests
  Code: {class}`~blochsim.SignalModel` (`states`), `EpgEngine.simulate` (`nstates`). Tests: *a refocused train agrees echo for echo*; *a spoiled train agrees over two hundred repetitions* (`test_against_epgpy.py`).
  :::
- **Represents an unbalanced gradient by a one-order shift and ideal spoiling by zeroing all transverse states.**

  :::{dropdown} Show code and tests
  Code: {func}`~blochsim.sequence.DephasingGradient`, {func}`~blochsim.sequence.Spoil`. Tests: *the hyperecho train matches crushed isochromats*; *rf spoiled flash matches crushed isochromats* (`test_epg_trains.py`).
  :::
- **Scales the flip angle by $B_1$, includes transmit phase, and combines channel sensitivities with static RF shim weights.**

  :::{dropdown} Show code and tests
  Code: `transmit_field`, {class}`~blochsim.sequence.ShimDefinition`. Tests: *channels in antiphase cancel*; *the field is the complex sum written out* (`test_transmit_array.py`).
  :::
- **Integrates shaped RF rotation across the slice and time-dependent multichannel pulses per voxel. A Pulseq-selected slab thicker than `NONSELECTIVE_THICKNESS_M` (20 mm) is represented by its centre rotation.**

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
- **Models diffusion attenuation and flow phase for a regular dephasing moment, and washout as replacement by relaxed spins.**

  :::{dropdown} Show code and tests
  Code: `TissueProperties` (`diffusion_um2_per_ms`, `velocity_m_per_s`). Tests: *a declared crusher actually damps* (`test_diffusion_kernels.py`); *flow actually moves the signal* (`test_flow_kernels.py`); *washout only shrinks the signal* (`test_washout_kernels.py`).
  :::

::::

### Limits

- **Gradient moments other than one per sequence.** Every unbalanced gradient winds one order, and diffusion and flow are scaled by one crusher moment, `crusher_dephasing_rad` across `voxel_size_m`. A bipolar pair or a velocity-encoding lobe has no representation.
- **Isochromat simulation.** A field distribution within the voxel is the Lorentzian $T_2'$ term on the samples, not a spatial ensemble.
- **Exchange between second pools.** Each exchanges with the free water alone, and the semisolid pool's $T_2$ takes one value per run.
- **Relaxation during a tabulated rotation.** A slice-profile or per-voxel rotation is a pure rotation; {func}`~blochsim.sequence.SampledPulse` is the route when relaxation during the pulse matters.

## Sequence description

### Capabilities

::::{container} capabilities

- **Reads the blocks of one declared Pulseq repetition (`TRSize`), converting each block into one RF, ADC or WAIT event.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.sequence.SequenceDescription.from_pulseq`. Tests: *the stream is the blocks the file lists*; *a file without a declared repetition is refused* (`test_pulseq_reader.py`).
  :::
- **Reads a sequence held in memory by pypulseq or pypulseqpp as it reads the file that sequence writes.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.sequence.SequenceDescription.from_pulseq`. Test: *a sequence in memory reads as the file it writes* (`test_pulseq_reader.py`).
  :::
- **Selects the repetition using `tr_index`, the file's `TRRef` or the first acquired repetition if the RF shapes and flip angles are consistent.**

  :::{dropdown} Show code and tests
  Code: `read_pulseq_description`. Test: *naming a repetition out of range is refused* (`test_pulseq_reader.py`).
  :::
- **Stamps an RF event at the isocentre of its pulse, with the flip angle the envelope integrates to on the declared RF raster.**

  :::{dropdown} Show code and tests
  Code: {func}`~blochsim.sequence.rf_definition`. Tests: *the pulse reads back at the angle it was written at* (`test_pulseq_reader.py`); *the dwell need not be the raster* (`test_rf_definition.py`).
  :::
- **Makes a pulse played under a slice-select gradient slice selective, with slice positions in units of the excitation's thickness.**

  :::{dropdown} Show code and tests
  Code: `read_pulseq_description`. Tests: *a pulse under a slice select gradient selects the slice it was designed for*; *a slice selective pulse from a file excites only its slice* (`test_pulseq_reader.py`).
  :::
- **Places the ADC event at the acquired sample nearest k-space centre along the traversed axes.**

  :::{dropdown} Show code and tests
  Code: `read_pulseq_description`. Test: *the echo sits where the trajectory crosses zero* (`test_pulseq_reader.py`).
  :::
- **Flags readouts nearest the global k-space centre using the echo-detection tolerance, for selection by `record="echo"`.**

  :::{dropdown} Show code and tests
  Code: `read_pulseq_description`, `EpgEngine.simulate`. Tests: *only the readout that crosses zero is an echo*; *recording echoes keeps the central readout alone* (`test_pulseq_reader.py`).
  :::
- **Decodes the description pulserver sends on an MRD stream, one per file of the sequence chain, in play order.**

  :::{dropdown} Show code and tests
  Code: {func}`~blochsim.sequence.read_mrd_description`. Tests: *a written stream reads back into the rows it was built from*; *every file of a chain is read in play order*; *a stream whose data arrives first is refused*; *the physiological waveforms ahead of the description are passed over*; *a kept series reads its description from its waveforms*; *a pulse is integrated on the raster its description states* (`test_mrd_reader.py`).
  :::
- **Reproduces the spoiled gradient-echo steady state from a description read either way.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.SignalModel.from_description`. Tests: *the steady state is the spoiled gradient echo closed form* (`test_pulseq_reader.py`); *a described sequence drives the spoiled gradient echo steady state* (`test_mrd_reader.py`).
  :::

::::

### Limits

- **Gradient moments.** A description holds one crusher moment for the whole sequence, `crusher_dephasing_rad` across `voxel_size_m`, given by the caller; neither file nor stream supplies it.
- **A slice-select gradient that varies under the pulse**, as in VERSE or ramp sampling: a file's pulse is selected by the gradient at its centre.
- **Pulses with a time shape of their own**, sampled unevenly in a Pulseq file, which are refused.
- **A gradient that belongs to no pulse or readout**, such as a preparation's own spoiler, which no handler reinstates.

## Derivatives

### Capabilities

::::{container} capabilities

- **Returns the signal and its Jacobian with respect to the tissue properties you name, for every voxel at once.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.SignalModel.jacobian`. Tests: *jacobian matches finite differences*; *signal matches undifferentiated call* (`test_jacobian_contract.py`).
  :::
- **Takes the same request as `diff=` in each functional form, returning `(signal, jacobian)` instead of the signal.**

  :::{dropdown} Show code and tests
  Code: {func}`~blochsim.simulate`, {meth}`~blochsim.SignalModel.jacobian`. Tests: *scalar derivative*; *multiple gradient* (`test_spgr_func.py`).
  :::
- **Returns no parameter axis for a string-valued differentiation request; a sequence of names introduces an axis before the samples.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.SignalModel.jacobian`. Test: *jacobian shapes* (`test_jacobian_contract.py`).
  :::
- **Refuses to differentiate a property the call did not give, and points to `backward()` for a sequence argument.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.SignalModel.jacobian`. Test: *differentiating a property the call did not give says so* (`test_signal_model.py`).
  :::
- **Differentiates a cost back to flip angles, phases and event durations through a fused adjoint kernel.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.SignalModel.__call__`. Tests: *a cost differentiates back to the sequence* (`test_signal_model.py`); *only duration flip and phase carry an event gradient* (`test_parameters.py`); *fused vjp matches the reference* (`test_vjp.py`).
  :::
- **Differentiates a cost that already contains a Jacobian, with both passes in the kernels.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.SignalModel.jacobian` under {meth}`torch.Tensor.backward`. Tests: *forward over reverse matches the reference*; *the second pass reaches the kernels* (`test_vjp.py`).
  :::
- **Computes the Cramer-Rao bound from a Jacobian, counting the real and imaginary channels as separate measurements.**

  :::{dropdown} Show code and tests
  Code: {func}`~blochsim.optim.crlb`. Tests: *the bound is the variance a fit actually reaches*; *a complex signal counts both channels*; *parameters no sequence can tell apart are refused* (`test_design.py`).
  :::
- **Minimizes a precision cost over bounded sequence parameters.**

  :::{dropdown} Show code and tests
  Code: {class}`~blochsim.optim.SequenceDesign`, {class}`~blochsim.optim.Bounded`. Tests: *a design lowers the cost it was given*; *the limits hold at every step* (`test_design.py`).
  :::

::::

### Limits

- **Derivatives beyond the second order.** A third is refused rather than returned incomplete (*a third derivative is refused*, `test_vjp.py`).
- **Forward mode with respect to sequence parameters** through {meth}`~blochsim.SignalModel.jacobian`, and reverse mode through NumPy or CuPy inputs: a gradient belongs to a torch tensor (*reverse mode still needs torch*, `test_array_backends.py`).
- **A full Jacobian with respect to the sequence.** Each reverse-mode pass gives the gradient of one scalar cost.

## Execution

### Capabilities

::::{container} capabilities

- **Keeps sufficiently small automatic workloads and supported differentiable calls on the input device.**

  :::{dropdown} Show code and tests
  Code: `blochsim/_execution.py`. Tests: *work too small to repay a launch runs where its tensors are* (`test_execution.py`); *a gradient through a simulator runs where its tensors are* (`test_chunks.py`).
  :::
- **Runs the host kernels over a pool of `torch.get_num_threads()` threads, or `BLOCHSIM_NUM_THREADS`, with the same answer at any count.**

  :::{dropdown} Show code and tests
  Code: `blochsim/_threads.hpp`. Tests: *fused vjp matches the reference*; *fused vjp is bitwise deterministic* (`test_vjp.py`).
  :::
- **Distributes large voxel batches across available GPUs, with support for CPU- and GPU-resident inputs.**

  :::{dropdown} Show code and tests
  Code: `blochsim/_execution.py`. Tests: *work that fits is shared evenly between the cards*; *a volume larger than the card is cut into chunks* (`test_execution.py`); *a device resident volume is chunked on its card and stays there* (`test_offload.py`).
  :::
- **Sizes a chunk to the smallest card's free memory less a reserve, so the cards hold a bounded share of the volume at a time.**

  :::{dropdown} Show code and tests
  Code: `blochsim/_execution.py`. Tests: *the reserve is left alone* (`test_execution.py`); *the device footprint stays inside the budget*; *the adjoint footprint stays inside the budget* (`test_offload.py`).
  :::
- **Partitions tissue batches while maintaining the corresponding transmit maps, slice profiles, rotations, pool parameters, diffusion and flow inputs.**

  :::{dropdown} Show code and tests
  Code: `blochsim/sequence/_accelerators.py`. Tests: *a chunked pass matches the whole volume*; *tabulated pools chunk like the whole volume*; *a chunk holds whole voxels when a table is read*; *a rotation per voxel is cut with its voxels* (`test_chunks.py`).
  :::
- **Keeps a call on the host, with one warning naming the extra to install, where torch sees a card but the GPU kernels are not installed; `cuda_available()` says which.**

  :::{dropdown} Show code and tests
  Code: `blochsim/_execution.py`, {func}`~blochsim.cuda_available`. Tests: *without the gpu kernels work past the crossover stays on the host*; *the missing gpu kernels are warned of once*; *without the gpu kernels a host simulation past the crossover runs*; *cuda is available only where torch sees a card and the kernels load* (`test_execution.py`).
  :::
- **Runs on the host or on named devices whatever the size, under `execution="cpu"` or `execution="cuda:0"`.**

  :::{dropdown} Show code and tests
  Code: `blochsim/_execution.py`. Tests: *the host can be demanded whatever the size*; *a named device is used however small the work*; *a device resident call can be forced back to the host* (`test_execution.py`).
  :::
- **Checks numerical agreement of signals, Jacobians and gradients across the supported execution policies.**

  :::{dropdown} Show code and tests
  Code: `blochsim/_execution.py`. Tests: *every route gives the same answer* (`test_execution.py`); *a streamed real adjoint matches the cpu run* (`test_offload.py`).
  :::
- **Applies the same policy to dictionary matching, PERK and the model operator of a reconstruction.**

  :::{dropdown} Show code and tests
  Code: {class}`~blochsim.estimators.DictionaryMatcher`, {class}`~blochsim.estimators.PERK`, {class}`~blochsim.ModelOperator`. Tests: *a match is the same wherever it runs*; *a mapping is the same wherever it runs*; *a small budget really does split the volume* (`test_streaming.py`); *a policy changes where the work runs and nothing else* (`test_operator.py`).
  :::
- **Reuses the sequence structure across calls when the protocol mapping supports rebinding (`resolve=True` by default).**

  :::{dropdown} Show code and tests
  Code: {class}`~blochsim.SignalModel`. Tests: *a resolved simulator stops packing*; *a resolved simulator answers what the plain one does*; *a layout the map cannot follow is refused* (`test_binding.py`).
  :::

::::

### Limits

- **More than 1024 states on a card.** A GPU launch holds one state order per thread of a block, so a simulation with more than 1024 orders, or a pooled one whose orders times pools pass 1024, is refused with the kernel's name. See {doc}`../technical-reference/kernels`.
- **Multi-node execution.** Several cards in one process are supported; several processes or machines are not.
- **Thresholds measured on your machine.** The work below which a call runs where it is is a fixed constant, not measured where it runs.
- **Memory you keep elsewhere.** Chunk sizing uses the free device memory measured at dispatch. Subsequent allocations by other processes may reduce the available memory.

## Parameter estimation

### Capabilities

::::{container} capabilities

- **Generates training signals from the specified simulator and returns a named map for each estimated property.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.estimators.PERK.fit`, {meth}`~blochsim.estimators.PERK.map`. Tests: *a mapping recovers a tissue it was trained over*; *the maps come back named and shaped like the volume* (`test_mapping.py`).
  :::
- **Matches by normalized correlation magnitude and estimates M0 from the score and unnormalized atom norm.**

  :::{dropdown} Show code and tests
  Code: {class}`~blochsim.estimators.DictionaryMatcher`. Tests: *dictionary matcher recovers complex scaled atoms* (`test_dictionary.py`); *a match answers with the density without touching an atom* (`test_uncertainty.py`).
  :::
- **Works in a low-rank temporal subspace, fitted here or passed in, and reports the signal energy it retains.**

  :::{dropdown} Show code and tests
  Code: {class}`~blochsim.Subspace`. Tests: *retained is the error it will cost* (`test_subspace.py`); *a subspace maps as well as the contrasts it replaces* (`test_mapping.py`).
  :::
- **Clusters the dictionary and excludes whole groups before scoring their atoms.**

  :::{dropdown} Show code and tests
  Code: `DictionaryMatcher(groups=...)`. Tests: *grouped matching finds what direct matching finds*; *most of the dictionary is ruled out* (`test_grouped.py`).
  :::
- **Estimates one parameter by interpolation of a monotonic signal feature.**

  :::{dropdown} Show code and tests
  Code: {class}`~blochsim.estimators.LookupTable`. Tests: *interpolating beats the grid it was built on*; *a t1 map is read from the two blocks* (`test_lookup.py`).
  :::
- **Trains a kernel ridge regression on random Fourier features.**

  :::{dropdown} Show code and tests
  Code: {class}`~blochsim.estimators.PERK`. Tests: *streaming reaches what holding the dictionary reaches* (`test_perk.py`); *perk is comparable to dictionary matching under noise* (`test_mapping_comparison.py`).
  :::
- **Takes separately measured maps, such as B1, in PERK.**

  :::{dropdown} Show code and tests
  Code: `fit(known=...)`. Tests: *a known property reaches the simulator and is asked for again* (`test_mapping.py`).
  :::
- **Returns an uncertainty map where the method defines one.**

  :::{dropdown} Show code and tests
  Code: `map(volume, uncertainty=True)`. Tests: *perk states a spread without repeating itself*; *a method that answers with a grid point says it has none* (`test_uncertainty.py`).
  :::

::::

### Limits

- **Spatial regularization.** Every estimator is voxel-wise; a spatial prior belongs to {doc}`../explanations/model-based-reconstruction`.
- **Neural-network estimators.** PERK's estimate is differentiable with respect to the signal, so it can sit inside one.
- **Nonlinear least squares.** A per-voxel Levenberg-Marquardt fit of the same simulator is bartorch's `apps.mobafit`, over a {class}`~blochsim.ModelOperator`; its answer depends on its starting point.
- **Declared equality constraints.** Two fractions summing to one are written into the model, with one of them as the unknown.

## Model-based reconstruction

### Capabilities

::::{container} capabilities

- **Wraps any simulator as an operator from parameter maps to contrast images, with a complex amplitude for proton density and receive phase.**

  :::{dropdown} Show code and tests
  Code: {class}`~blochsim.ModelOperator`. Tests: *the operator is the model*; *the amplitude costs no pass* (`test_operator.py`).
  :::
- **Applies the Jacobian and its adjoint without forming it.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.ModelOperator.A_jvp`, {meth}`~blochsim.ModelOperator.A_vjp`. Tests: *the directional derivative is the jacobian contracted*; *the adjoint is the adjoint* (`test_operator.py`).
  :::
- **Enforces box bounds through variable transformations. Equality constraints can be incorporated by reparameterizing the model in terms of its independent variables.**

  :::{dropdown} Show code and tests
  Code: `ModelOperator(bounds=...)`. Tests: *a bound holds however far the variable goes* (`test_operator.py`); *an equality constraint is the model written on what is free* (`test_constraints.py`).
  :::
- **Hands the temporal basis to a subspace encoding operator, and reads maps from the coefficients it returns.**

  :::{dropdown} Show code and tests
  Code: {attr}`~blochsim.Subspace.basis_transposed`, {meth}`~blochsim.estimators.DictionaryMatcher.from_coefficients`. Tests: *the basis goes out in the layout the encoding reads*; *one mapping supplies the basis and reads what comes back* (`test_subspace_route.py`).
  :::
- **Converts to a deepinv physics, so deepinv's optimizers and priors apply to the composed chain.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.ModelOperator.physics`. Tests: *it composes with a linear encoding operator*; *a deepinv optimizer drives the composed operator* (`test_deepinv.py`).
  :::

::::

### Limits

- **The encoding**: sampling, non-uniform FFT, coil sensitivities, density compensation. bartorch's operators, mri-nufft's and deepinv's `LinearPhysics` all compose with the model operator.
- **The solver.** bartorch's `nlop.SignalModel` adapts the BlochSim model operator to a nonlinear BART operator; `nlop.irgnm` inverts it under an encoding, `apps.moba` from k-space and `apps.mobafit` voxel by voxel from images.
- **Regularizers**, which enter through the linear solver of each Gauss-Newton step (`irgnm(..., inner=...)`).

## Sequence design

### Capabilities

::::{container} capabilities

- **Minimizes a cost over named protocol parameters, each passed to the cost by keyword.**

  :::{dropdown} Show code and tests
  Code: {class}`~blochsim.optim.SequenceDesign`. Tests: *a design lowers the cost it was given*; *several parameters are designed together* (`test_design.py`).
  :::
- **Keeps each parameter strictly between its limits at every step.**

  :::{dropdown} Show code and tests
  Code: {class}`~blochsim.optim.Bounded`. Test: *the limits hold at every step* (`test_design.py`).
  :::
- **Computes the Cramér-Rao bound from a signal Jacobian, and refuses parameters the sequence cannot separate.**

  :::{dropdown} Show code and tests
  Code: {func}`~blochsim.optim.crlb`. Tests: *the bound is the variance a fit actually reaches*; *parameters no sequence can tell apart are refused* (`test_design.py`).
  :::
- **Designs one train per shot in a single batched simulation.**

  :::{dropdown} Show code and tests
  Code: {class}`~blochsim.optim.SequenceDesign`, {class}`~blochsim.optim.Bounded`. Test: *a batch of trains is designed in one simulation* (`test_design.py`).
  :::
- **Reuses the event structure across the calls of a design loop, rebuilding only the values that change.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.SignalModel.__call__`. Tests: *a resolved simulator answers what the plain one does* (`test_binding.py`); *an image quality design fits in its budget* (`test_design.py`).
  :::
- **Returns the cost at every step, and stops early when a callback returns `True`.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.optim.SequenceDesign.minimize`. Test: *a callback can stop early* (`test_design.py`).
  :::

::::

### Limits

- **Hardware and safety limits.** BlochSim provides scalar parameter bounds and differentiable objectives, not scanner safety enforcement. Gradient timing, amplitude and slew, PNS and SAR require separate sequence design and safety checks.
- **Global optimization.** The optimizer descends from the starting values, and the result depends on them.
- **Predefined costs** other than {func}`~blochsim.optim.crlb`. A blur, contrast or power term is a function you write.
- **Writing the designed protocol** to a Pulseq file.
