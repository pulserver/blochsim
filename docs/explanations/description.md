# Sequence description

```{admonition} TL;DR
:class: tldr

- A description is the timeline of RF pulses, ADC windows and waits of one repetition.
- It comes from a layout, a Pulseq file or a scanner stream, and the same simulator plays all three.
- Gradients are not read from the file: the simulator's handlers supply the dephasing.
```

The previous pages built the fast spin echo from a layout. The same sequence
is usually written elsewhere, in a Pulseq file or by the scanner. A sequence written elsewhere is simulated from its Pulseq file or from the
stream a scanner sends during the acquisition, without restating its
parameters. For the signal, a sequence reduces to a timeline of RF pulses, ADC
windows and waits, each with a timestamp. That timeline is the *description*.

## Sequence descriptions

A description lists, in time order:

- **RF events.** Each carries an amplitude in Hz, a phase in rad, a frequency offset in Hz, an RF use (excitation, refocusing, inversion, saturation, preparation or other) and a reference to a shape.
- **ADC events.** Each carries the samples of one readout, a role and an echo flag.
- **Waits.** The time between events, during which relaxation, off-resonance and gradients act.

Gradient waveforms are not part of it. A gradient matters to the signal only
through the dephasing it winds, so the description records timing and the
handlers decide what each event dephases ({doc}`signal-model`). A Pulseq file
supplies the events block by block; a scanner stream supplies them as the
sequence plays. Both yield the same description, so the same handlers play
either.

## Excitation of a fast spin echo

The fast spin echo file opens with its excitation. Take it to be a block holding a rectangular RF pulse of amplitude 250 Hz and duration 1 ms,
tagged as an excitation, followed by a block with an ADC of 64 samples 5 ms later.
The pulse is an RF event whose flip angle is the amplitude times the integral
of its envelope:

$$
\alpha = 2\pi \, |a| \int_0^{\tau} e(t)\,\mathrm{d}t = 2\pi \times 250\ \text{Hz} \times 1\ \text{ms} = \frac{\pi}{2},
$$

where $a$ is the event amplitude in Hz, $e(t)$ the envelope, equal to one for a
rectangle, and $\tau$ the pulse duration. The excitation handler plays a 90°
pulse. The ADC block is an ADC event, played by the readout handler. The 4 ms
between the end of the pulse and the readout is a wait, played by the delay
handler with a duration of 4 ms. Timestamps are stored in microseconds and
converted to seconds and radians at the handlers.

## Descriptions in code

```python
description = fse.describe(flip=flip, ESP=10.0, TR=3000.0)
len(description.events), len(description.adc_events)

scanned = FSESimulator.from_pulseq("fse.seq", states=20)
scanned.simulate(T1=830.0, T2=80.0)
```

```text
(25, 8)
tensor([0.839, 0.776, 0.717, 0.663, 0.613, 0.567, 0.524, 0.484])
```

- {meth}`~blochsim.Simulator.describe` returns the timeline the simulator
  plays: every RF pulse, wait and ADC window with its timestamp, and the eight
  ADC windows that become the eight echoes.
- {meth}`~blochsim.Simulator.from_pulseq` builds the same simulator from a
  Pulseq file; flip angles, spacing and repetition time come from the file, so
  only the tissue is passed.
- The file of the gallery plays its own refocusing train, so its echoes differ
  from the 180° train above.

## Pulseq blocks and events

```{figure} /generated/figures/sequence_description.png
:width: 100%
:alt: Thirteen Pulseq blocks above the events they are read as, and the readout k-space coordinate crossing zero at each ADC timestamp.

Above, the first thirteen blocks of a spin-echo train and the events they are
read as; blocks holding only gradients become WAITs. Below, the readout
coordinate $k_x$ at every ADC sample: each ADC event is stamped at its zero
crossing.
```

### Event classification

A block holding a pulse becomes an RF event, one holding only an ADC an ADC
event, and any other a WAIT; a block holding both is read as the pulse. An RF
event carries the Pulseq use tag, which selects the handler: refocusing,
inversion and saturation pulses reach their own, and any other pulse the
excitation handler. An ADC event carries a role among the repetition's samples
and the echo flag; `record="acquired"` keeps every sample whose role is not
`NON_ACQUIRED`.

### RF shapes

Events name a definition rather than carry a waveform. Rows of the Pulseq RF
library that differ only in amplitude, phase or frequency, as RF spoiling
writes them, share one definition. The flip angle is $2\pi$ times the
magnitude of the event amplitude times the envelope's integral, taken on the
`RadiofrequencyRasterTime` the description carries.

### Timing

Timestamps count from the start of the repetition read, not of the scan, so a
description does not depend on where in the file it was taken. The repetition
lasts the sum of its block durations.

## Wrapping up

The simulator now returns the echoes of the scan that actually ran. Echoes alone do not give $T_2$, nor say which refocusing angles would measure it best: both need to know how the echoes change when $T_2$ or the angles change ({doc}`derivatives`).

```{note}
API: {meth}`~blochsim.Simulator.from_pulseq`, {meth}`~blochsim.Simulator.from_description`.
```

```{tip}
Gallery:

- {doc}`../generated/autoexamples/01-framework/04-description-based-simulation`: a description inspected, then simulated from a Pulseq file and through two sets of handlers.
- {doc}`../generated/autoexamples/01-framework/02-advanced-physics`: a shaped pulse from an RF definition, integrated across the slice.
```
