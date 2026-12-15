# Sequence description

A sequence written elsewhere is simulated from its Pulseq file or from the
stream a scanner sends during the acquisition, without restating its
parameters.

## Description reading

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

```{note}
API: {meth}`~blochsim.Simulator.from_pulseq`, {meth}`~blochsim.Simulator.from_description`.
```

```{tip}
Gallery:

- {doc}`../generated/autoexamples/01-framework/04-description-based-simulation`: a description inspected, then simulated from a Pulseq file and through two sets of handlers.
- {doc}`../generated/autoexamples/01-framework/02-advanced-physics`: a shaped pulse from an RF definition, integrated across the slice.
```
