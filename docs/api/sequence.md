# Sequences

```{eval-rst}
.. currentmodule:: blochsim.sequence
```

Device-agnostic description of an acquisition: a list of events with the
timing and tissue interaction each carries, shared by the interpreter, the
estimators and the sequence optimizer.

Simulators are written on {doc}`model`, which also holds the temporal basis a
run spans. Concepts are in
{doc}`../explanations/description`.

## Operators

Modules a sequence is assembled from. An operator is a function returning
the events it plays and the time it holds the timeline; `@` composes two
operators into one. {func}`SampledPulse` plays a waveform as one hard pulse per
sample, with relaxation, precession and exchange between samples.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.sequence.SequenceModule` | One module of a sequence: the events it plays and the time it spans. |
| {obj}`~blochsim.sequence.Excitation` | Excitation pulse. |
| {obj}`~blochsim.sequence.Refocusing` | Refocusing pulse, between crusher gradients by default. |
| {obj}`~blochsim.sequence.Inversion` | Ideal inversion pulse. |
| {obj}`~blochsim.sequence.Saturation` | Off-resonance saturation pulse that deposits power in a semisolid pool. |
| {obj}`~blochsim.sequence.SampledPulse` | Shaped pulse played as one hard pulse per sample, with free evolution between. |
| {obj}`~blochsim.sequence.AdcSample` | One ADC sample of the transverse magnetization. |
| {obj}`~blochsim.sequence.Delay` | Delay, optionally carrying a gradient action. |
| {obj}`~blochsim.sequence.DephasingGradient` | Unbalanced gradient of zero duration. |
| {obj}`~blochsim.sequence.Spoil` | Ideal transverse spoiling of zero duration. |
| {obj}`~blochsim.sequence.bSSFPSample` | Balanced SSFP readout: a sample, then the rest of the repetition time. |
| {obj}`~blochsim.sequence.FISPSample` | Unbalanced SSFP readout (FISP): a sample, then one unbalanced gradient. |
| {obj}`~blochsim.sequence.PSIFSample` | Reversed SSFP readout (PSIF): one unbalanced gradient, then a sample. |
| {obj}`~blochsim.sequence.SPGRSample` | Spoiled gradient-echo readout: a sample, then ideal transverse spoiling. |
| {obj}`~blochsim.sequence.FSESample` | Fast spin-echo readout: the sample at a spin echo, marked as the echo centre. |

## Pulses and shims

{func}`rf_definition` builds an RF definition from a complex envelope, one row
per transmit channel. {class}`ShimDefinition` holds the amplitude and phase of
each channel. A simulator takes them as `pulse=` and `shims=`.
{func}`compose_spinor` composes the rotation a shaped pulse leaves on each
spin, differentiably with respect to the samples.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.sequence.rf_definition` | Return the RF definition of a pulse envelope. |
| {obj}`~blochsim.sequence.ShimDefinition` | Transmit shim: a complex weight per channel for static parallel transmit. |
| {obj}`~blochsim.sequence.compose_spinor` | Return the Cayley-Klein pair of a shaped pulse, composed over its samples. |

## Description

The event stream a layout composes to, or a scanner sequence is read into.
{meth}`SequenceDescription.from_operators` builds one from operators,
{meth}`SequenceDescription.from_pulseq` reads a Pulseq `.seq` file or an
in-memory sequence, {func}`read_mrd_description` reads those an MRD stream
carries ahead of its first acquisition, and
{meth}`~blochsim.Simulator.from_description` simulates any of them.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.sequence.SequenceDescription` | Event stream and RF resources of one repetition of a sequence. |
| {obj}`~blochsim.sequence.read_mrd_description` | Read an MRD stream up to its sequence description. |

| Object | Description |
| --- | --- |
| {obj}`~blochsim.sequence.SequenceEvent` | One WAIT, RF or ADC event of a description. |
| {obj}`~blochsim.sequence.RfDefinition` | RF waveform and timing that RF events refer to. |
| {obj}`~blochsim.sequence.RfShape` | One Pulseq shape, derivative and run-length encoded. |
| {obj}`~blochsim.sequence.TissueProperties` | Tissue and transmit-field properties of a voxel. |
| {obj}`~blochsim.sequence.EventType` | Kind of an event, in the numbering of Pulserver sequence-description streams. |
| {obj}`~blochsim.sequence.RfUse` | Pulseq RF-use tag of a pulse. |
| {obj}`~blochsim.sequence.RfMode` | How a pulse's rotation is reached. |
| {obj}`~blochsim.sequence.AdcRole` | Role of an ADC event among those that make up one echo. |
| {obj}`~blochsim.sequence.EventAction` | What the sequence does around an event, beyond the event itself. |
| {obj}`~blochsim.sequence.ideal_rf_definition` | Return the definition of a pulse that turns instantly and selects nothing. |
| {obj}`~blochsim.sequence.integrate_slice_profile` | Ask for a pulse to be integrated across the slice. |
| {obj}`~blochsim.sequence.ExactSliceProfile` | Where across the slice a pulse is integrated. |

## Presets and registry

Four operator sets cover the standard sequence families, and a class assigns
one as `operators`. `SPOILED_OPERATORS` plays a spoiled gradient-echo readout,
`UNBALANCED_OPERATORS` an unbalanced SSFP readout, `BALANCED_OPERATORS` a balanced one and
`REFOCUSED_OPERATORS` a refocused train with crushers. {func}`arrange_operators` lays operators
out in time, {func}`combine_operators` packages several as one, and the registry names an
operator so a description can refer to it.

| Object | Description |
| --- | --- |
| `SPOILED_OPERATORS` | Operators of a spoiled gradient-echo sequence. |
| `UNBALANCED_OPERATORS` | Operators of an unbalanced SSFP sequence. |
| `BALANCED_OPERATORS` | Operators of a balanced SSFP sequence. |
| `REFOCUSED_OPERATORS` | Operators of a refocused echo train. |
| {obj}`~blochsim.sequence.arrange_operators` | Lay operators out in time and return their events and end time. |
| {obj}`~blochsim.sequence.combine_operators` | Package operators as one operator. |
| {obj}`~blochsim.sequence.register_operator` | Register an operator factory under a name. |
| {obj}`~blochsim.sequence.operator` | Return the registered operator factory for a name. |
| {obj}`~blochsim.sequence.operator_names` | Return every registered operator name, in registration order. |

## Engine

| Object | Description |
| --- | --- |
| {obj}`~blochsim.sequence.EpgEngine` | Run a description on the fused EPG kernels. |
| {obj}`~blochsim.sequence.SimulationResult` | What one run of an engine recorded. |
| {obj}`~blochsim.sequence.pack_description` | Pack a description's events into the buffers a kernel reads. |
| {obj}`~blochsim.sequence.simulate_subspace` | Simulate a dictionary and return its leading temporal basis. |
| {obj}`~blochsim.sequence.execution_device` | Set where per-voxel work runs inside the block. |
