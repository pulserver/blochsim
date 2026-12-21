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

from figure_style import PAGE_WIDTH, SERIES, legend_outside

warnings.filterwarnings("ignore")
# The gallery runs a script from its own directory; a shell may not.
SEQ_FILE = next(
    candidate
    for candidate in (Path("fse.seq"), Path("examples/01-framework/fse.seq"))
    if candidate.exists()
)
# sphinx_gallery_end_ignore

# %%
# Pulseq import
# -------------
#
# A reduced event stream contains RF, ADC and wait blocks with timestamps.
# The concrete EPG model imports those events and interprets them using its
# own event handlers.
import torch

from blochsim.models import FSEModel, MRFModel

# %%
# Import the Pulseq file into the concrete model. FSE handlers represent
# crusher gradients around refocusing pulses; MRF handlers represent
# unbalanced readouts. Identical event timings can therefore give different
# signals.
from_file = FSEModel.from_pulseq(SEQ_FILE, states=20)
file_signal = from_file(T1=1000.0, T2=torch.tensor([80.0, 110.0]))
other = MRFModel.from_pulseq(SEQ_FILE, states=20)(T1=1000.0, T2=80.0)
print(f"FSE versus MRF handler difference: {(file_signal[0] - other).abs().max():.3g}")

from blochsim import SimulationResult

result = SimulationResult(from_file, T1=1000.0, T2=torch.tensor([80.0, 110.0]))
print(result.signal.shape)
# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(PAGE_WIDTH, 0.4 * PAGE_WIDTH))
for row, name in enumerate(("white matter", "grey matter")):
    ax.plot(file_signal[row].abs(), "o-", color=SERIES[row], label=name)
ax.set(xlabel="echo", ylabel="|signal| (a.u.)")
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The importer reads the echo timings, refocusing angles and RF shapes from
# the file. The ``TRSize`` definition specifies the number of blocks per
# repetition. Each readout is reduced to the acquired sample nearest the
# k-space centre, which is the echo centre for this FSE file. The EPG model does not reconstruct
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
