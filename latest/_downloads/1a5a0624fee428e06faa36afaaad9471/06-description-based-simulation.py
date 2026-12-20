"""
================================
6. Description-based simulation
================================

In Lesson 3, we generated sequence events from the acquisition parameters
of a signal model. The same events can be imported from a Pulseq file or
a sequence description exported by the scanner. This lesson demonstrates
how to evaluate a signal model using imported event timings.

**Learning objectives**

- Inspect a sequence description: events, timestamps and RF definitions.
- Simulate an imported description using a concrete model, and understand the role
  of the handlers.
- Simulate a Pulseq file with ``from_pulseq``.

Previous: :doc:`05-advanced-physics`. Next: :doc:`07-custom-operator`, which
adds a custom preparation and readout.
"""

# %%
# .. colab-link::
#    :needs_gpu: 0
#
#    !pip install blochsim matplotlib
#    !wget --quiet --no-clobber https://raw.githubusercontent.com/pulserver/blochsim/main/docs/figure_style.py
#    !wget --quiet --no-clobber https://raw.githubusercontent.com/pulserver/blochsim/main/examples/01-framework/fse.seq

# sphinx_gallery_start_ignore
import warnings
from pathlib import Path

import matplotlib.pyplot as plt

from figure_style import MUTED, PAGE_WIDTH, SERIES, legend_outside

warnings.filterwarnings("ignore")
# The gallery runs a script from its own directory; a shell may not.
SEQ_FILE = next(
    candidate
    for candidate in (Path("fse.seq"), Path("examples/01-framework/fse.seq"))
    if candidate.exists()
)
# sphinx_gallery_end_ignore

# %%
# Sequence description
# --------------------
#
# A :class:`~blochsim.sequence.SequenceDescription` lists the RF pulses,
# ADC windows and waits in a repetition, together with their timestamps
# and relevant parameters. It is the input to event-based simulation.
#
# A model's ``describe`` method generates this description from its
# layout and acquisition parameters. For example, inspect the 60-degree
# FSE train from Lesson 1:
import torch

from blochsim.models import FSEModel
from blochsim.sequence import SequenceDescription

fse = FSEModel(ESP=5.0, TR=3000.0)
flip = torch.full((48,), 60.0)

description = fse.describe(flip=flip, ESP=5.0, TR=3000.0)
print(f"{len(description.events)} events, {len(description.adc_events)} readouts")

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(PAGE_WIDTH, 0.35 * PAGE_WIDTH))
description.plot(ax, upto_s=6 * 5e-3)
ax.set(ylim=(-8, 105))
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The first 30 ms show the excitation and the refocusing pulses centred
# between readouts. The description includes RF and readout timings and the RF
# definitions, but not a full gradient waveform. Pulseq import uses gradient
# information to locate readout centres and determine slice-selection
# gradients; EPG dephasing is specified separately.
#
# Simulation from a description
# -----------------------------
#
# Pass the description to the concrete model constructor to initialize it from an existing
# description in place of its layout. Supply tissue properties and simulation
# settings when evaluating the model:
from_events = FSEModel(description, states=193, T1=1000.0, T2=80.0)
signal = from_events()

# %%
# The model's event handlers still determine the idealized dephasing
# associated with RF pulses and readouts. For example, ``FSEModel``
# includes crushers around refocusing pulses. In contrast,
# :class:`~blochsim.models.MRFModel` includes a unit EPG shift after each
# readout. Compare signals using the same imported timings:
from blochsim.models import MRFModel

as_mrf = MRFModel(description, states=193, T1=1000.0, T2=80.0)
wrong = as_mrf()

# sphinx_gallery_start_ignore
reference = fse(flip=flip, T1=1000.0, T2=80.0, states=193)
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
echoes = range(1, 49)
ax.plot(
    echoes, reference.abs().reshape(-1), color=MUTED, lw=3, label="FSEModel, layout"
)
ax.plot(
    echoes, signal.abs().reshape(-1), color=SERIES[0], label="FSE handlers, description"
)
ax.plot(
    echoes, wrong.abs().reshape(-1), color=SERIES[1], label="MRF handlers, description"
)
ax.set(xlabel="echo", ylabel="|signal| (a.u.)", xlim=(1, 48), ylim=(0, None))
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The layout and description-based FSE signals agree exactly for this example. The
# description also stores the total repetition duration, including recovery
# after the last echo. The MRF readout applies an additional gradient shift;
# with those handlers the same RF and ADC timings no longer describe the
# CPMG echo train. The simulator class therefore matters when interpreting
# an imported description.
#
# Scanner stream
# --------------
#
# During acquisition, Pulserver can stream a description of the running
# sequence with the raw data. :func:`~blochsim.sequence.read_mrd_description`
# reads it from MRD, and the model constructor uses its
# handlers. This lets a reconstruction use the exported RF and ADC timings
# while still relying on the modeled dephasing assumptions.
#
# Pulseq file
# -----------
#
# ``from_pulseq`` reads the description from a ``.seq`` file, parsed by
# pypulseq. The file below is a short FSE:
from_file = FSEModel(SequenceDescription.from_pulseq(SEQ_FILE), states=20)
file_signal = from_file(T1=1000.0, T2=torch.tensor([80.0, 110.0]))

# sphinx_gallery_start_ignore
read = from_file.describe()
echo_ms = torch.tensor([event.timestamp_us for event in read.adc_events]) * 1e-3
from blochsim.sequence import RfUse

excitation_us = next(
    event.timestamp_us
    for event in read.events
    if event.type.name == "RF" and event.rf_use == RfUse.EXCITATION
)
echo_ms = echo_ms - 1e-3 * excitation_us
print(f"{len(read.adc_events)} echoes, {echo_ms[1] - echo_ms[0]:.1f} ms apart")
fig, axes = plt.subplots(2, 1, figsize=(PAGE_WIDTH, 0.65 * PAGE_WIDTH))
read.plot(axes[0])
axes[0].set(ylim=(-8, 200))
legend_outside(axes[0])
for row, name in enumerate(("white matter", "grey matter")):
    axes[1].plot(echo_ms, file_signal[row].abs(), "o-", color=SERIES[row], label=name)
axes[1].set(xlabel="time after excitation (ms)", ylabel="|signal| (a.u.)")
legend_outside(axes[1])
plt.show()
# sphinx_gallery_end_ignore

# %%
# The importer reads the echo timings, refocusing angles and RF shapes from
# the file. The ``TRSize`` definition specifies the number of blocks per
# repetition. Each readout is reduced to the acquired sample nearest the
# k-space centre, which is the echo centre for this FSE file. The time axis
# is relative to the excitation centre. The EPG model does not reconstruct
# the whole readout waveform or validate scanner gradients.
#
# Exercise
# --------
#
# Import fse.seq with FSEModel.from_pulseq and simulate white and grey matter
# using T1 = 1 s and T2 = 80 and 110 ms. Plot the events and echo amplitudes.
# Compare the signal obtained from the description of a 48-echo, 60-degree
# FSE train using FSEModel and MRFModel to identify the effect of their
# different dephasing assumptions.
