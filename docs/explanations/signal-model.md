# Signal model

```{admonition} TL;DR
:class: tldr

- A signal model is a {class}`~blochsim.Simulator` subclass: its tissue properties and event operators as class attributes, and a layout of one repetition.
- The layout is the default description; a Pulseq file or an MRD stream can replace it, and the handlers still play every event.
- Batching, derivatives, devices, estimation and design are written once against this interface.
```

Given a sequence and a tissue, blochsim returns the signal and its
derivatives. A sequence is written once, as a signal model; the shipped
simulators use only the public API a new model uses.

## Sequence, tissue and signal

An MR sequence, as far as the signal is concerned, is a timeline of three
kinds of event: RF pulses, waits during which gradients wind the magnetization
and relaxation acts, and readouts. Everything a sequence does to a voxel
follows from the order of these events and their numbers: flip angles,
phases and durations. The tissue is a set of properties of the voxel, $T_1$,
$T_2$ and, when a sequence is sensitive to them, $B_1$, $B_0$, diffusion or
a second pool. The signal is the transverse magnetization of the voxel at each
readout, and the model of a sequence is the function

$$
s = M(\text{sequence parameters},\ \text{tissue properties}).
$$

BlochSim evaluates $M$ by applying one operator per event to the state of the
voxel ({doc}`epg`). A signal model states which operator plays each kind of
event, the *handlers*, and in which order the events of one repetition occur,
the *layout*. Two sequences that differ only in timing or flip angles are one
model with different numbers; two that differ in what a readout does to the
magnetization are different models. A saturation-recovery sequence, for
example, repeats a saturation pulse, a wait of $T_S$ and a spoiled readout,
and its model is those three handlers and a layout that lists them for each
$T_S$.

The handlers are separate from the layout because a sequence read from a Pulseq
file or a scanner stream carries pulses, readouts and timing but no gradients.
The handlers supply what the file leaves out: whether a readout is followed by
a spoiler, a rewinder or nothing. The same handlers therefore play a layout
written in Python and a description read from elsewhere.

## Capabilities

::::{container} capabilities

- **Builds a sequence from a subclass that states its properties and operators and implements `layout`.**

  :::{dropdown} Show code and tests
  Code: {class}`~blochsim.Simulator`. Tests: *a protocol with no layout says so*; *a trigger table defaults to the bare operators* (`test_state_machine.py`).
  :::
- **Composes operators with `@`, each starting where the previous one ends.**

  :::{dropdown} Show code and tests
  Code: `SequenceModule.__matmul__`. Test: *a bare operator follows the one before it* (`test_operators.py`).
  :::
- **Takes the sequence parameters at construction, and lets a call override them.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.Simulator.bind`. Test: *the protocol may be overridden per call* (`test_state_machine.py`).
  :::
- **Returns the description the layout produced, with the timestamp of every event.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.Simulator.describe`. Test: *the repetition lasts as long as the operators do* (`test_description_helper.py`).
  :::
- **Simulates a description read from a Pulseq file or an MRD stream, skipping the layout.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.Simulator.from_pulseq`, {meth}`~blochsim.Simulator.from_description`. Tests: *a description handed over whole skips the layout* (`test_state_machine.py`); *the steady state is the spoiled gradient echo closed form* (`test_pulseq_reader.py`).
  :::
- **Plays a read description through the handlers of the class it is given to, which supply the dephasing it does not carry.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.Simulator.from_description`. Test: *which simulator reads a stream is what decides the dephasing* (`test_state_machine.py`).
  :::
- **Carries a tissue property into the kernels only when a call gives it as a map.**

  :::{dropdown} Show code and tests
  Code: `blochsim/_model/_state_machine.py`. Tests: *a property the model does not declare stays out of the kernel*; *a declared property given a map reaches the kernel* (`test_signal_model.py`).
  :::
- **Accepts a closed form (`evaluate`) in place of a layout, with the same batching and derivatives.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.Simulator.evaluate`. Test: *a closed form travels the same way* (`test_array_backends.py`).
  :::
- **Returns the signal in the array library it was given: NumPy, CuPy or PyTorch.**

  :::{dropdown} Show code and tests
  Code: {meth}`~blochsim.Simulator.simulate`. Test: *the signal comes back in the library it was asked in* (`test_array_backends.py`).
  :::

::::

## Division of responsibility

- **Gradient waveforms and spatial encoding**, which belong to sequence design tools such as pypulseqpp. An event dephases by whole configuration orders.
- **The reconstruction encoding**, which a model-based reconstruction takes from mri-nufft or bartorch.
- **Safety checks** on gradients, PNS or SAR.

## Method

```{figure} /generated/figures/signal_model.png
:width: 100%
:alt: Three sources of a description, the description, the handlers, and the signal.

A description comes from the layout, a Pulseq file or an MRD stream. The
handlers play its events, and the kernels return the signal and its
derivatives.
```

### Properties and operators

`properties` maps the names a call takes to tissue fields, and `fixed` holds
the fields the model keeps at one value. `operators` picks a preset of event
operators: `SPOILED_OPERATORS`, `UNBALANCED_OPERATORS`, `BALANCED_OPERATORS` or `REFOCUSED_OPERATORS`. A class
attribute named after a kind of event overrides the preset's operator for that
event. A pulse is played by the handler its Pulseq RF use names:
`excitation`, `refocusing`, `inversion`, `saturation`, `preparation` or
`other`, and a pulse with no use by `excitation`. An ADC event is played by
`readout` and a wait by `delay`. A description carries no gradient events: a
gradient is an action of the event it follows or precedes, so the handler
decides, for example, whether a readout is followed by an unbalanced gradient,
ideal spoiling or a rewinder. The built-in readouts `SPGRSample`,
`FISPSample`, `bSSFPSample` and `FSESample` cover the four sequence
families.

### Layout

`layout` takes the sequence parameters in milliseconds and degrees, and
returns the operators of one repetition, built through `self.operators`, in
seconds and radians. The first call builds the description; later calls
rebind the numbers onto it.

## Examples

- {doc}`../generated/autoexamples/01-framework/01-first-simulation`: a shipped simulator over three tissues.
- {doc}`../generated/autoexamples/01-framework/03-custom-signal-model`: a new signal model against its closed form.
- {doc}`../generated/autoexamples/01-framework/04-description-based-simulation`: one description, two sets of handlers.
- {doc}`../generated/autoexamples/01-framework/05-custom-operator`: new operators composed with `@`.
