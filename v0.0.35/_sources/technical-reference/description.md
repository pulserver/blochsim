# Sequence description: reading rules

This page specifies the conversion of Pulseq sequences and MRD streams into a
{class}`~blochsim.sequence.SequenceDescription`. The
{doc}`../explanations/description` explains how signal models use this representation.

## Events

| Kind | Timestamp | Payload, in wire order |
| --- | --- | --- |
| `WAIT` | block start | none |
| `RF` | pulse isocentre, `delay + center` | definition id, use, amplitude, phase (rad), frequency offset (Hz), shim id, slice-select gradient (Hz/m) |
| `ADC` | sample nearest the readout's own $k = 0$ | role, phase (rad), echo flag |

Timestamps are in microseconds relative to the selected repetition. Access the positional payload through named properties such as `rf_amplitude_hz` and `adc_role`.

Each event also carries an action word (`EventAction`): `CRUSH_BEFORE` and
`CRUSH_AFTER` around a refocusing pulse, `SHIFT_AFTER` and `SPOIL_AFTER` after
a sample. A description read from a file or a stream has no actions; they are
assigned by the simulator when it converts the description into its event operators.

### RF use

RF use follows the Pulseq classification: `EXCITATION`, `REFOCUSING`,
`INVERSION`, `SATURATION`, `PREPARATION`, `OTHER` or `UNKNOWN` when no use is specified.
{class}`~blochsim.SignalModel` dispatches the tags `REFOCUSING`, `INVERSION`, `SATURATION`, `PREPARATION` and `OTHER` to the respective handlers. `EXCITATION` and unknown use tags are preserved by default. The RF use, rather than flip angle, determines the handler.

### ADC role and echo flag

The ADC role classifies a readout relative to other readouts in the repetition: `SINGLE` for a single or several equivalent central readouts, `ECHO_CENTER` for a unique central readout, `NON_CENTER` for the remaining acquired readouts and `NON_ACQUIRED` for a window with no acquisition. The echo flag separately identifies the readouts nearest the global k-space centre, according to the tolerance defined below.
`record="all"` keeps every ADC event, `"acquired"` those whose role is not
`NON_ACQUIRED`, and `"echo"` those flagged.

## Pulseq block conversion

A Pulseq file is a table of blocks, each holding at most one RF pulse, one
gradient per axis and one ADC window. Each block produces one event: RF if the block contains an RF pulse, ADC if
it contains an ADC window but no RF pulse, and WAIT otherwise. Gradients do not
produce independent events.

PyPulseq parses the file and calculates its k-space trajectory. An in-memory
PyPulseq or pypulseqpp sequence with the same reading interface is processed
identically. The reader uses gradients only to determine each ADC event's
timestamp from the trajectory and the magnitude of the three-axis slice-select
gradient at the RF pulse centre.

### Repetition selection

The required `TRSize` definition gives the number of blocks in one repetition; the reader does not infer a repetition period. The repetition is selected by `tr_index` (in units of repetitions), then by the file's `TRRef`, and otherwise by the first acquiring repetition. The reader rejects this last implicit selection if acquiring repetitions contain different RF shapes or flip angles. An RF-spoiling phase increment does not, by itself, distinguish these repetitions.

```python
from blochsim.models import FSEModel
from blochsim.sequence import SequenceDescription

# Evaluate using the tissue parameters. The imported description supplies
# the echo spacing, train length, refocusing angles and RF waveforms.
train = FSEModel(SequenceDescription.from_pulseq("fse.seq"), states=20)
signal = train(T1=830.0, T2=80.0)
```

## RF definitions

RF events reference a waveform definition. The Pulseq reader consolidates library entries that differ only by amplitude, phase or frequency while sharing the waveform magnitude, phase and time shapes.

A definition can specify sample phases and times, a sampled slice-select
gradient, up to eight frequency bands and one envelope per transmit channel.
These fields determine the rotation mode ({doc}`epg`).

### Flip angle

The flip angle of an event is $2\pi\,|A \int e(t)\,\mathrm{d}t|$ for the event
amplitude $A$ and the definition's envelope $e$, integrated on the RF raster
specified by `rf_raster_time_s`. Sample times are expressed in units of this
raster, preserving the duration of a pulse with a different dwell time. Using
a different RF raster to interpret the definition scales the flip angles by
the ratio of the two raster times.

The two sources normalise differently:

| Source | Envelope | Event amplitude |
| --- | --- | --- |
| Pulseq file, {func}`~blochsim.sequence.rf_definition` | integral $1/(2\pi)$ s | flip angle in radians |
| MRD stream | peak of one | Hz |

For an RF pulse with slice-select gradient $G$, the assigned bandwidth is
$G\,\Delta z$. The reference slice thickness $\Delta z$ is the excitation's
small-tip bandwidth (the full width at half maximum of the Fourier transform
of its envelope) divided by its slice-select gradient. All pulses use slice
positions in units of $\Delta z$, preserving relative slice thicknesses.
Pulses without a gradient have zero assigned bandwidth and are non-selective.
The reader uses the gradient at the pulse centre, not its temporal variation.
Nonuniform RF sample times are unsupported because imported definitions are
evaluated with one sample per dwell.

## Echo detection

The reader determines an ADC event time from the Pulseq trajectory $k=\bar\gamma\int G\,\mathrm{d}t$, using $\bar\gamma$ in Hz/T (or accounting for prior RF refocusing in the calculated trajectory). The readout centre is the sample closest to zero along the swept axes. An
axis is considered swept when its span during the readout exceeds $10^{-6}$ of its largest absolute
coordinate there (or of 1 m$^{-1}$, whichever is larger).

```{figure} /generated/figures/description_echo.png
:width: 100%
:alt: Eight k-space lines, one through the origin, and their distances from it.

One repetition of an eight-echo spin-echo train. Every readout crosses zero
along the readout direction; one also crosses the centre of the phase-encoding
direction.
```

The role and echo flag are determined from all instances of each ADC block position within the repetitions.

**Echo flag.** The minimum $|k|$ at the readout centre is compared with the
minimum across the scan. The tolerance is $10^{-5}$ times the largest absolute
k-space coordinate plus $10^{-6}$ m$^{-1}$. This tolerance accommodates numerical trajectory errors while normally excluding finite phase-encoding offsets.

**ADC role.** The norm includes only the axes swept by the readout. A CPMG
echo may therefore be central regardless of its phase-encoding index. With
multiple readouts, a norm is classified as central if its difference from the
minimum is at most $10^{-3}$ times the maximum norm. Other readouts are
`NON_CENTER`. A unique central readout is `ECHO_CENTER`; multiple equivalent
central readouts, such as the echoes of a CPMG train or the blades of a
PROPELLER acquisition, are classified as `SINGLE`.

The train in the figure is the tied case: all eight roles are `SINGLE`, and one
echo flag is set.

## MRD stream

The Pulserver reconstruction proxy reads the sequence file associated with a
series and transmits its description as ISMRMRD waveforms between the XML
header and the first acquisition. These waveforms are retained in the stored
MRD series. Each sequence-chain file has a header (`waveform_id` 1024), an
event list (1025) and one waveform per RF definition (1026). Each waveform
contains a vector of 32-bit words prefixed by its length, distributed across
channels to limit each channel to 65,535 samples. Floating-point values are
bit-cast; float64 values occupy two words in low-word-first order.

- Header: format version, subsequence index, number of subsequences, number of
  events, number of RF definitions, `tr_duration_us`, `rf_raster_time_s`.
- Event list: subsequence index, number of events, then ten words an event:
  type, `timestamp_us` (float64), and the seven float32 parameters in the wire
  order above.
- RF definition: subsequence index, id, bandwidth, number of bands, eight band
  offsets, band bandwidth, a word left 0, then for the magnitude, phase and time
  shapes whether each is given and its uncompressed and stored sample counts,
  then the samples of those given.

{func}`~blochsim.sequence.read_mrd_description` skips physiological waveforms
and returns the XML header and descriptions in execution order, leaving the
stream positioned at the first acquisition. The internal function
`blochsim.sequence._mrd.description_from_waveforms` extracts descriptions from
a stored series. Before the description, only filename, configuration, header,
text and waveform messages are accepted. The description
carries no shim definitions, no per-sample slice-select gradient, no crusher
dephasing or voxel size, and no event actions.

## Gradients

Pulseq does not label gradients by purpose. Distinguishing a crusher from a
phase-encoding gradient would require interpreting gradient moments throughout
the repetition. The EPG model quantizes gradient-induced dephasing to integer
configuration-order shifts. A description specifies one reference crusher
dephasing `crusher_dephasing_rad` across a voxel of width `voxel_size_m`.
Their ratio sets the reference spatial phase gradient for diffusion and flow;
zero dephasing disables both effects.

The signal model's handlers determine gradient-induced shifts associated with RF
pulses and samples (see {doc}`../explanations/signal-model`):

```python
from blochsim.models import FSEModel, MRFModel
from blochsim.sequence import SequenceDescription

# The same file, read as a refocused train and as an unbalanced one.
refocused = FSEModel(SequenceDescription.from_pulseq("scan.seq"))
unbalanced = MRFModel(SequenceDescription.from_pulseq("scan.seq"))
```

Arbitrary gradient moments are not represented in an imported description.
Examples include bipolar pairs, velocity-encoding lobes and crushers with
different areas. The reader also does not preserve independent preparation
spoilers: gradient actions are assigned by the RF and ADC event handlers,
not by standalone gradient events.
