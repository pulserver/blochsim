"""
=================================
Refocusing trains by prescription
=================================

You design the refocusing flip angles of long fast spin echo trains by
prescribing the echo amplitudes and inverting the extended phase graph, the
way 3D FSE sequences (CUBE, SPACE, VISTA) are designed. You then design a
Busse train, read its contrast-equivalent echo time, and choose the centre
echo that gives a requested T2 weighting.

The design of :doc:`01-echo-train-design` minimizes a cost by gradient
descent; this one is direct: one echo at a time, the states before a pulse
fix the echo after it as a function of that pulse's angle alone, so each
angle is the root of a scalar equation.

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
# The angles fall from 90 degrees towards a pseudo steady state near 37
# degrees. Play them in :class:`~blochsim.simulators.FSESimulator` (one
# playing, enough states for every pathway, no relaxation) to check:
from blochsim.simulators import FSESimulator

check = FSESimulator(flip=torch.as_tensor(flips), ESP=4.0, repetitions=1, states=41)
played = check.simulate(T1=1e12, T2=1e12).abs()
print(f"largest difference: {np.abs(played.numpy() - echoes).max():.1e}")

# %%
# Busse trains
# ------------
#
# A 3D FSE train is long, a hundred echoes or more, so its echoes must not
# decay to nothing before the end, and the echo at the centre of k-space sets
# the contrast. :func:`~blochsim.trains.busse_flips` prescribes an opening
# transient, a rise through the centre echo and a linear rise to the end, and
# finds the levels so that the train plays the angles asked for: lowest
# ``min_flip`` before the centre, ``centre_flip`` at it, ``max_flip`` first
# and last. With the defaults:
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
# Low refocusing angles store part of the magnetization along z, where it
# does not decay with T2, so an echo is less T2-weighted than its echo time
# says. The contrast-equivalent echo time is the echo time a 180-degree spin
# echo would need for the same T2 decay of a reference tissue:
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
# What this example did, stated the way you would ask an agent for it:
#
# .. code-block:: text
#
#    With blochsim.trains, invert a 40-echo CPMG train prescribed at half the
#    excited magnetization and check the angles with FSESimulator. Design a
#    120-echo Busse train, simulate it for white matter, grey matter and CSF,
#    plot its contrast-equivalent echo times, and pick the centre echo for a
#    contrast-equivalent TE of 100 ms.
