# Signal model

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

## Worked example: saturation recovery

A saturation pulse sets the longitudinal magnetization to zero, the voxel
recovers for a time $T_S$, and an excitation of flip angle $\alpha$ reads it. With
perfect spoiling, the signal at each $T_S$ is

$$
s(T_S) = M_0 \left(1 - e^{-T_S/T_1}\right) \sin\alpha ,
$$

where $M_0$ is the equilibrium magnetization (the unit of the signal), $T_S$ the
recovery time in ms, $T_1$ the longitudinal relaxation time in ms and $\alpha$ the
flip angle in rad. For $T_1 = 830$ ms, $\alpha = 10°$ and $T_S = 400$ ms the
factor is $(1 - e^{-0.482}) \sin 10° = 0.383 \times 0.174 = 0.067$.

As a signal model, the sequence is three handlers and a layout. The saturation
handler plays a 90° pulse and a spoiler, the delay handler lets the voxel
recover for $T_S$, and the excitation and readout handlers play $\alpha$ and
record. The layout lists, for each $T_S$, saturation, delay, excitation and
readout. The simulator plays these events in order on the state of the voxel
({doc}`epg`) and returns one sample per readout; its magnitude agrees with $s(T_S)$ to
float32 round-off, and its phase is the transverse phase left by the excitation.

## Conventions

- Sequence parameters are in ms and degrees; the layout converts to s and rad.
- The signal is in units of $M_0$, with one row per voxel and one column per readout.
- Tissue properties are scalars (one voxel) or tensors (a map); every voxel is simulated at once.
- Naming a tissue property in a call turns its physics on; a property left out costs nothing.

## Signal model construction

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

```{note}
API: {class}`~blochsim.Simulator`, {func}`~blochsim.simulate`, {func}`~blochsim.sequence.combine_operators`.
```

```{tip}
Gallery:

- {doc}`../generated/autoexamples/01-framework/01-first-simulation`: a shipped simulator over three tissues.
- {doc}`../generated/autoexamples/01-framework/03-custom-signal-model`: a new signal model against its closed form.
- {doc}`../generated/autoexamples/01-framework/04-description-based-simulation`: one description, two sets of handlers.
- {doc}`../generated/autoexamples/01-framework/05-custom-operator`: new operators composed with `@`.
```
