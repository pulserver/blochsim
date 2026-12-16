# Signal model

```{admonition} TL;DR
:class: tldr

- A simulator is a sequence (its layout of events) plus the tissue properties it is evaluated at.
- Ideal refocusing gives an exponential echo train; a 126° pulse at $B_1 = 0.7$ does not, so an exponential fit returns a wrong $T_2$.
- Handlers decide what each kind of event plays; the layout decides their order and timing.
```

## Simulation in a nutshell

blochsim turns a pulse sequence and a tissue into the signal the scanner would
record, together with its derivatives, in eight stages:

1. a **signal model** states the sequence;
2. the **extended phase graph** computes its signal;
3. a **sequence description** reads the same sequence from a file;
4. **derivatives** say how the signal changes with tissue and protocol;
5. an **execution policy** runs all of it over a whole volume;
6. **parameter estimation** inverts the signal into maps;
7. **model-based reconstruction** does so from undersampled k-space;
8. **sequence design** chooses the protocol.

## A non-ideal fast spin echo

Consider a fast spin echo (FSE) of white matter
($T_1 = 830$ ms, $T_2 = 80$ ms) at 7 T: a 90° excitation, then eight
refocusing pulses of nominal 180° spaced by ESP = 10 ms, repeated every
3 s. At 7 T the transmit field varies across the head, and in this voxel the
pulses reach only 70 % of their nominal angle ($B_1 = 0.7$): the refocusing
pulses are 126°, not 180°.

With ideal refocusing, the $n$-th echo has a closed form,

$$
s_n = M_0\, e^{-n\,\mathrm{ESP}/T_2},
$$

where $M_0$ is the equilibrium magnetization (the unit of the signal), $n$ the
echo number, ESP the echo spacing in ms and $T_2$ the transverse relaxation time
in ms. The shipped simulator gives both cases:

```python
import torch
from blochsim.simulators import FSESimulator

fse = FSESimulator(ESP=10.0, TR=3000.0)  # ms
flip = torch.full((8,), 180.0)  # degrees
ideal = fse.simulate(flip=flip, T1=830.0, T2=80.0)
real = fse.simulate(flip=flip, T1=830.0, T2=80.0, B1=0.7)
```

```text
|ideal|: 0.856 0.756 0.667 0.589 0.519 0.458 0.404 0.357
|real| : 0.608 0.673 0.522 0.500 0.441 0.391 0.346 0.321
```

- The ideal train is the closed form, scaled by about 3 % by the incomplete
  $T_1$ recovery over the 3 s repetition.
- The real train is not a decaying exponential: the second echo is brighter
  than the first. Pulses below 180° split the magnetization into pathways that
  are refocused at later echoes, the stimulated echoes.
- Fitting $e^{-n\,\mathrm{ESP}/T_2}$ to the real train therefore returns a wrong
  $T_2$. A model of the scan has to carry those pathways.

## Sequences, tissues and signals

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

## Conventions

- Sequence parameters are in ms and degrees; the layout converts to s and rad.
- The signal is in units of $M_0$, with one row per voxel and one column per readout.
- Tissue properties are scalars (one voxel) or tensors (a map); every voxel is simulated at once.
- Naming a tissue property in a call turns its physics on; a property left out costs nothing.

## Handlers and layout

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

For the FSE, the excitation handler plays the 90° pulse, the refocusing handler
plays each refocusing pulse between its crushers, and the readout handler
records the echo. The layout lists the excitation, then for each echo a
refocusing pulse and a readout.

## Wrapping up

A signal model states which events the FSE plays and in which order. It does not say what a 126° refocusing pulse does to the magnetization, which is what produces the bright second echo. The extended phase graph computes that ({doc}`epg`).

```{note}
API: {class}`~blochsim.Simulator`, {func}`~blochsim.simulate`, {func}`~blochsim.sequence.combine_operators`.
```

```{tip}
Gallery:

- {doc}`../generated/autoexamples/01-framework/01-first-simulation`: a shipped simulator over three tissues.
- {doc}`../generated/autoexamples/01-framework/02-sequence-operators`: operators, presets and a spin echo built from them.
- {doc}`../generated/autoexamples/01-framework/03-custom-signal-model`: the fast spin echo rebuilt in the shipped form, and a saturation recovery against its closed form.
- {doc}`../generated/autoexamples/01-framework/04-closed-form-signal-model`: a closed-form spin echo against the shipped one.
- {doc}`../generated/autoexamples/01-framework/06-description-based-simulation`: one description, two sets of handlers.
- {doc}`../generated/autoexamples/01-framework/07-custom-operator`: new operators composed with `@`.
```
