# Sequences

```{eval-rst}
.. currentmodule:: blochsim.sequence
```

This module defines the RF, ADC and free-evolution event description, RF resources and the EPG simulation engine. For the physical operators, see {doc}`operators`. For the signal-model interface, see {doc}`model`; for description conventions, see {doc}`../explanations/description`.

## Pulses and shims

{func}`rf_definition` constructs an RF definition from complex waveform samples. {class}`ShimDefinition` specifies static complex transmit weights. Supply these to a signal model using `pulse=` and `shims=`. {func}`compose_spinor` computes the net rotation of a shaped pulse and supports differentiation with respect to the waveform samples.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.sequence.rf_definition` | Return the RF definition of a pulse envelope. |
| {obj}`~blochsim.sequence.ShimDefinition` | Transmit shim: a complex weight per channel for static parallel transmit. |
| {obj}`~blochsim.sequence.compose_spinor` | Return the Cayley-Klein pair of a shaped pulse, composed over its samples. |

## Description

A time-ordered representation of the events of one sequence repetition.
{meth}`SequenceDescription.from_operators` builds one from operators,
{meth}`SequenceDescription.from_pulseq` reads a Pulseq `.seq` file or an
in-memory sequence, {func}`read_mrd_description` reads the sequence description from an MRD stream
before the first acquisition, and
{meth}`~blochsim.SignalModel.from_description` initializes a signal model from the resulting description.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.sequence.SequenceDescription` | Event stream and RF resources of one repetition of a sequence. |
| {obj}`~blochsim.sequence.read_mrd_description` | Read an MRD stream up to its sequence description. |

| Object | Description |
| --- | --- |
| {obj}`~blochsim.sequence.SequenceEvent` | One WAIT, RF or ADC event of a description. |
| {obj}`~blochsim.sequence.RfDefinition` | Waveform and timing referenced by RF events. |
| {obj}`~blochsim.sequence.RfShape` | One Pulseq shape, derivative and run-length encoded. |
| {obj}`~blochsim.sequence.TissueProperties` | Tissue and transmit-field properties of a voxel. |
| {obj}`~blochsim.sequence.EventType` | Kind of an event, in the numbering of Pulserver sequence-description streams. |
| {obj}`~blochsim.sequence.RfUse` | Pulseq RF-use tag of a pulse. |
| {obj}`~blochsim.sequence.RfMode` | RF rotation evaluation mode (instantaneous, profiled or dynamic). |
| {obj}`~blochsim.sequence.AdcRole` | Role of an ADC event among those that make up one echo. |
| {obj}`~blochsim.sequence.EventAction` | EPG gradient and spoiling actions associated with an event. |
| {obj}`~blochsim.sequence.ideal_rf_definition` | Definition of an instantaneous nonselective RF rotation. |
| {obj}`~blochsim.sequence.integrate_slice_profile` | Configure shaped-pulse integration across the slice. |
| {obj}`~blochsim.sequence.ExactSliceProfile` | Slice-profile sampling and flip-angle interpolation settings. |

## Event handlers

| Object | Description |
| --- | --- |
| {obj}`~blochsim.sequence.EventHandlers` | Map event roles to operator classes. |

## Engine

| Object | Description |
| --- | --- |
| {obj}`~blochsim.sequence.EpgEngine` | Run a description on the fused EPG kernels. |
| {obj}`~blochsim.sequence.SimulationResult` | Complex signal samples, timestamps and acquisition indices. |
| {obj}`~blochsim.sequence.pack_description` | Convert sequence events to the arrays required by the simulation kernels. |
| {obj}`~blochsim.sequence.simulate_subspace` | Simulate a dictionary and return its leading temporal basis. |
| {obj}`~blochsim.sequence.execution_device` | Select the simulation device within a context. |
