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
| {obj}`~blochsim.sequence.Operator` | One module of a sequence: the events it plays and the time it spans. |
| {obj}`~blochsim.sequence.Excitation` | Excitation pulse. |
| {obj}`~blochsim.sequence.Refocusing` | Refocusing pulse, between crusher gradients by default. |
| {obj}`~blochsim.sequence.Inversion` | Ideal inversion pulse. |
| {obj}`~blochsim.sequence.Saturation` | Off-resonance saturation pulse that deposits power in a semisolid pool. |
| {obj}`~blochsim.sequence.SampledPulse` | Shaped pulse played as one hard pulse per sample, with free evolution between. |
| {obj}`~blochsim.sequence.Readout` | One ADC sample of the transverse magnetization. |
| {obj}`~blochsim.sequence.Delay` | Delay, optionally carrying a gradient action. |
| {obj}`~blochsim.sequence.Dephase` | Unbalanced gradient of zero duration. |
| {obj}`~blochsim.sequence.Spoil` | Ideal transverse spoiling of zero duration. |
| {obj}`~blochsim.sequence.bSSFPReadout` | Balanced SSFP readout: a sample, then the rest of the repetition time. |
| {obj}`~blochsim.sequence.SSFPFidReadout` | Unbalanced SSFP readout (FISP): a sample, then one unbalanced gradient. |
| {obj}`~blochsim.sequence.SSFPEchoReadout` | Reversed SSFP readout (PSIF): one unbalanced gradient, then a sample. |
| {obj}`~blochsim.sequence.SPGRReadout` | Spoiled gradient-echo readout: a sample, then ideal transverse spoiling. |
| {obj}`~blochsim.sequence.FSEReadout` | Fast spin-echo readout: the sample at a spin echo, marked as the echo centre. |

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
