# Sequence description

```{admonition} TL;DR
:class: tldr

- A sequence description records the RF events, ADC windows and timing of a repetition.
- An event-based signal model can use a description generated from a Python layout or imported from Pulseq or MRD.
- Gradients in a Pulseq file help establish RF slice selection and ADC timing; gradient-induced EPG shifts are determined by the model's handlers.
```

A sequence description provides the event timing required for simulation without manually restating the pulse angles and echo times used during an acquisition. It is not a full waveform-based Bloch simulation of the scanner sequence.

## Sequence descriptions

A description contains an ordered list of events:

- RF events specify an amplitude (whose normalization depends on the source), frequency offset in Hz, phase in radians, use tag and RF definition.
- ADC events specify a readout time, receiver phase, role and echo flag.
- WAIT events identify gradient-only or empty sequence blocks and other intervals.

The signal model's handlers map these events to magnetization operators. In a Pulseq import the gradient waveforms are used to find the RF slice-selection gradient and the readout sample nearest the centre of k-space along the traversed axes. Arbitrary gradient waveforms are not propagated as independent EPG operators. The model must therefore specify sequence-specific dephasing, and the caller must supply the crusher moment if the selected physics requires it ({doc}`signal-model`).

## Excitation of a fast spin echo

Consider a block containing a rectangular 1 ms RF pulse with constant amplitude 250 Hz, tagged as an excitation. Its flip angle is

$$
\alpha = 2\pi \, |a| \int_0^{\tau} e(t)\,\mathrm{d}t = 2\pi \times 250\ \text{Hz} \times 1\ \text{ms} = \frac{\pi}{2},
$$

where $a$ is the RF amplitude in Hz, $e(t)$ the dimensionless envelope (unity for this rectangle) and $\tau$ the duration. BlochSim timestamps the RF event at the pulse's isocentre (0.5 ms for this pulse). If a readout is centred at 5 ms, the elapsed time between the two event centres is 4.5 ms. The handler supplies the corresponding RF rotation and free-evolution operators. Timestamps are stored in microseconds, while the simulation operators use seconds and radians.

## Descriptions in code

```python
from blochsim.sequence import SequenceDescription

description = fse.describe(flip=flip, ESP=10.0, TR=3000.0)
len(description.events), len(description.adc_events)

scanned = FSEModel(SequenceDescription.from_pulseq("fse.seq"), states=20)
scanned(T1=830.0, T2=80.0)
```

```text
(25, 8)
tensor([0.839, 0.776, 0.717, 0.663, 0.613, 0.567, 0.524, 0.484])
```

- {meth}`~blochsim.SignalModel.describe` returns the RF pulses, waits and ADC windows with their timestamps. The eight ADC windows correspond to the eight echoes.
- {meth}`~blochsim.sequence.SequenceDescription.from_pulseq` reads the flip angles and timing from a Pulseq file. Pass the description to the concrete model constructor, then evaluate the model with tissue parameters.
- The gallery's Pulseq file specifies a different refocusing train, so its echoes differ
  from the 180° train above.

## Pulseq blocks and events

```{figure} /generated/figures/sequence_description.png
:width: 100%
:alt: Thirteen Pulseq blocks above the events they are read as, and the readout k-space coordinate crossing zero at each ADC timestamp.

Above: the first thirteen blocks of a spin-echo train and their corresponding events. Gradient-only blocks become WAIT events. Below, the readout
coordinate $k_x$ at every ADC sample: each ADC event is stamped at the acquired sample nearest the centre of k-space along the sampled direction.
```

### Event classification

A Pulseq block with RF becomes an RF event, a block with ADC but no RF becomes an ADC event, and other blocks become WAIT events. An RF event's use tag selects the handler. ADC roles identify the samples within a repetition; `record="acquired"` selects events whose role is not `NON_ACQUIRED`.

### RF shapes

Multiple RF events may reference the same RF definition while differing in amplitude, phase or frequency. The nominal flip angle is calculated using the integral of the RF envelope and the declared `RadiofrequencyRasterTime`. Pulseq imports normalize the envelope integral to 1/(2π) s, so the corresponding imported event amplitude is the nominal flip angle in radians; MRD descriptions with peak-normalized envelopes use amplitude in Hz.

### Timing

Event timestamps are measured relative to the beginning of the selected repetition. Its duration is the sum of the corresponding block durations.



```{note}
API: {meth}`~blochsim.sequence.SequenceDescription.from_pulseq`, {class}`~blochsim.SignalModel`.
```

```{tip}
Gallery:

- {doc}`../generated/autoexamples/01-framework/06-description-based-simulation`: a description inspected, then simulated from a Pulseq file and through two sets of handlers.
- {doc}`../generated/autoexamples/01-framework/05-advanced-physics`: a shaped pulse from an RF definition, integrated across the slice.
```
