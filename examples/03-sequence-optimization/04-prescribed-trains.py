"""
=================================
Refocusing trains by prescription
=================================

This example designs variable refocusing flip angles for long fast spin-echo
trains by prescribing the echo amplitudes and inverting the extended phase
graph. Unlike gradient descent in :doc:`01-echo-train-design`, it solves the
scalar refocusing-angle problem one echo at a time. It then illustrates a
Busse-type train and selects the central echo for a target contrast-equivalent
echo time.

**Learning objectives**

- Invert a prescribed echo amplitude train with
  :func:`~blochsim.trains.prescribed_flips`, and check it with
  :class:`~blochsim.simulators.FSESimulator`.
- Design a Busse train with :func:`~blochsim.trains.busse_flips`.
- Compute contrast-equivalent echo times with
  :func:`~blochsim.trains.effective_te`, and choose a centre echo with
  :func:`~blochsim.trains.busse_centre_echo`.

Prerequisites: Course lessons :doc:`../01-framework/01-first-simulation` and
:doc:`../01-framework/03-custom-signal-model`.
"""

# %%
# .. colab-link::
#    :needs_gpu: 0
#
#    !pip install blochsim matplotlib
#    !wget --quiet --no-clobber https://raw.githubusercontent.com/pulserver/blochsim/main/docs/figure_style.py

# sphinx_gallery_start_ignore
import warnings

import matplotlib.pyplot as plt

from figure_style import MUTED, PAGE_WIDTH, SERIES, legend_outside

warnings.filterwarnings("ignore")
TISSUES = ("white matter", "grey matter", "CSF")
# sphinx_gallery_end_ignore

# %%
# A prescribed train
# ------------------
#
# Ask for every echo of a 40-echo CPMG train to be half the excited
# magnetization, without relaxation. :func:`~blochsim.trains.prescribed_flips`
# returns the angles and the echoes they give, which equal the prescription
# wherever it can be met:
import numpy as np
import torch

from blochsim.trains import prescribed_flips

flips, echoes = prescribed_flips(np.full(40, 0.5))
print(flips[:6].round(1))

# %%
# Verify the prescribed echo amplitudes with :class:`~blochsim.simulators.FSESimulator`.
# Use one repetition, sufficient configuration states, and effectively infinite
# relaxation times to reproduce the design assumptions.
from blochsim.simulators import FSESimulator

check = FSESimulator(flip=torch.as_tensor(flips), ESP=4.0, repetitions=1, states=41)
played = check.simulate(T1=1e12, T2=1e12).abs()
print(f"largest difference: {np.abs(played.numpy() - echoes).max():.1e}")

# %%
# Busse trains
# ------------
#
# A long 3D FSE train can use variable refocusing angles to sustain signal and
# reduce RF deposition relative to a constant 180-degree train. For specified
# minimum, central and maximum angles, :func:`~blochsim.trains.busse_flips`
# constructs the schedule by prescribing an echo evolution and inverting it.
# The contrast also depends on the echo ordering, tissue and preparation.
from blochsim.trains import busse_flips

ESP = 4.0  # ms
train = busse_flips(120)
T1 = torch.tensor([830.0, 1330.0, 4000.0])
T2 = torch.tensor([80.0, 110.0, 2000.0])
signal = FSESimulator(flip=torch.as_tensor(train), ESP=ESP, TR=1500.0, states=40)
signal = signal.simulate(T1=T1, T2=T2).abs()

# sphinx_gallery_start_ignore
fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 0.38 * PAGE_WIDTH))
axes[0].plot(range(1, 121), train, color=SERIES[0])
axes[0].set(xlabel="echo", ylabel="flip angle (deg)", ylim=(0, 130))
for row, name in enumerate(TISSUES):
    axes[1].plot(range(1, 121), signal[row], color=SERIES[row], label=name)
axes[1].set(xlabel="echo", ylabel="|signal| (a.u.)", ylim=(0, None))
legend_outside(axes[1])
plt.show()
# sphinx_gallery_end_ignore

# %%
# Contrast-equivalent echo time
# -----------------------------
#
# Stimulated-echo pathways temporarily store magnetization longitudinally, so
# elapsed echo time does not directly describe the extent of T2 decay.
# :func:`~blochsim.trains.effective_te` computes a contrast-equivalent echo time
# for specified reference tissue relaxation times. This is not a universal
# replacement for nominal TE.
from blochsim.trains import effective_te

equivalent = effective_te(train, ESP=ESP, T1=1000.0, T2=100.0)
actual = ESP * np.arange(1, 121)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
ax.plot(actual, actual, color=MUTED, lw=1, label="echo time")
ax.plot(actual, equivalent, color=SERIES[0], label="contrast-equivalent")
ax.set(xlabel="echo time (ms)", ylabel="TE (ms)")
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# A protocol asks for a contrast-equivalent TE, and the centre echo is chosen
# to give it. :func:`~blochsim.trains.busse_centre_echo` designs the train for
# every centre the length allows and returns the nearest, with its
# equivalent TE:
from blochsim.trains import busse_centre_echo

centre, achieved = busse_centre_echo(100.0, 120, ESP)
print(
    f"centre echo {centre}, equivalent TE {achieved:.1f} ms, echo time {ESP * (centre + 1):.0f} ms"
)

# %%
# The echo read at about 250 ms of a train is as T2-weighted as a 100 ms spin
# echo, which is how a long 3D train still gives a T2-weighted image.
#
# Specification
# -------------
#
# A reproducible specification of this example:
#
# .. code-block:: text
#
#    With blochsim.trains, invert a 40-echo CPMG train prescribed at half the
#    excited magnetization and check the angles with FSESimulator. Design a
#    120-echo Busse train, simulate it for white matter, grey matter and CSF,
#    plot its contrast-equivalent echo times, and pick the centre echo for a
#    contrast-equivalent TE of 100 ms.
