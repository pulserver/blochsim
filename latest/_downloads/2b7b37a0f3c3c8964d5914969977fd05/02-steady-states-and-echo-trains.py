"""
=============================
Steady states and echo trains
=============================

You simulate the gradient-echo and spin-echo trains beyond the course's fast
spin echo: the spoiled and balanced steady states and the trains that approach
them, the frequency-modulated and hybrid-state variants of balanced SSFP, the
hyperecho and the stimulated echo. Each closed form is checked against the EPG
train it describes.

**Learning objectives**

- Relate a train from equilibrium to the steady state it approaches.
- Read the off-resonance profile of balanced SSFP, and how a frequency sweep
  removes its bands.
- Use a hyperecho to undo the stimulated-echo pathways of low refocusing angles.
- Separate the spin echo and the stimulated echo of three pulses.

Prerequisites: Course lessons :doc:`../01-framework/01-first-simulation` and
:doc:`../01-framework/02-sequence-operators`.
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

from figure_style import PAGE_WIDTH, SERIES, legend_outside

warnings.filterwarnings("ignore")
# sphinx_gallery_end_ignore

# %%
# Spoiled steady state
# --------------------
#
# A spoiled gradient echo destroys the transverse magnetization after every
# readout, so its steady state is
#
# .. math::
#
#    S = M_0 \sin\alpha \, \frac{1 - E_1}{1 - E_1 \cos\alpha}\, e^{-T_E/T_2^*},
#    \qquad E_1 = e^{-T_R/T_1}.
#
# :class:`~blochsim.simulators.SPGRSimulator` is that formula.
# :class:`~blochsim.simulators.FLASHSimulator` plays the train from
# equilibrium, shot by shot, with ideal spoiling:
import torch

from blochsim.simulators import FLASHSimulator, SPGRSimulator

steady = SPGRSimulator(flip=10.0, TR=10.0, TE=0.0).simulate(T1=1000.0, T2star=40.0)
train = FLASHSimulator(flip=10.0, TR=10.0, TE=0.0, nshots=800, pulse_duration=0.0)
approach = train.simulate(T1=1000.0, T2=80.0)
print(f"steady state {steady.abs():.4f}, last shot {approach[-1].abs():.4f}")

# %%
# Starting from equilibrium, the initial shots are brighter than the steady
# state in this example. The settling rate depends on T1, TR and the flip
# angle.
#
# Balanced steady state
# ---------------------
#
# A balanced train rewinds every gradient, so the transverse magnetization is
# kept and refocused each TR. Its steady state depends on T2/T1 and on the
# phase a voxel accrues over one TR, which makes the signal a periodic
# function of the off-resonance, with dark bands every :math:`1/T_R`.
# :class:`~blochsim.simulators.bSSFPSimulator` is the Freeman-Hill closed form;
# :class:`~blochsim.simulators.TrueFISPSimulator` plays the train:
from blochsim.simulators import TrueFISPSimulator, bSSFPSimulator

offsets = torch.linspace(-200.0, 200.0, 161)  # Hz
profile = bSSFPSimulator(flip=30.0, TR=5.0).simulate(T1=1000.0, T2=100.0, B0=offsets)
played = TrueFISPSimulator(flip=30.0, TR=5.0, nshots=800, pulse_duration=0.0)
last = played.simulate(T1=1000.0, T2=100.0, B0=offsets[::20])[..., -1]
error = (last.abs() - profile[::20].abs()).abs().max() / profile.abs().max()
print(f"largest difference: {error:.1e}")

# %%
# Frequency modulation
# --------------------
#
# Frequency-modulated SSFP varies the RF phase increment over the train, moving
# the frequency response across an off-resonance period. If the modulation is
# sufficiently slow and the transient response small, averaging the magnitude
# over a full sweep can reduce banding. A finite sweep need not be perfectly
# independent of off-resonance.
from blochsim.simulators import fmSSFPSimulator

swept = fmSSFPSimulator(flip=30.0, TR=5.0, nshots=400)
swept = swept.simulate(T1=1000.0, T2=100.0, B0=offsets).abs().mean(-1)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
ax.plot(offsets, profile.abs(), color=SERIES[0], label="bSSFP")
ax.plot(
    offsets[::20],
    last.abs(),
    "o",
    ms=4,
    mfc="none",
    color=SERIES[0],
    label="TrueFISP, last shot",
)
ax.plot(offsets, swept, color=SERIES[1], label="fmSSFP, sweep mean")
ax.set(xlabel="off-resonance (Hz)", ylabel="|signal| (a.u.)", ylim=(0, None))
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Hybrid state
# ------------
#
# Hybrid-state free precession varies the flip angle gradually along a balanced
# train so that the magnetization direction approximately follows the
# instantaneous steady-state direction while its magnitude evolves
# transiently. This hybrid response encodes both T1 and T2.
# :class:`~blochsim.simulators.HSFPSimulator` is its closed form for a train
# that repeats:
from blochsim.simulators import HSFPSimulator

flips = 60.0 * torch.sin(torch.linspace(0.0, torch.pi, 400)) ** 2
hybrid = HSFPSimulator(flip=flips, TR=4.5).simulate(
    T1=1000.0, T2=torch.tensor([50.0, 100.0])
)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
for row, t2 in enumerate((50, 100)):
    ax.plot(hybrid[row].abs(), color=SERIES[row], label=f"T2 = {t2} ms")
ax.set(xlabel="shot", ylabel="|signal| (a.u.)", ylim=(0, None))
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Hyperecho
# ---------
#
# Refocusing below 180 degrees transfers magnetization among several
# coherence pathways (lesson 1). A hyperecho train arranges mirrored RF
# rotations around a central 180-degree pulse to refocus these pathways
# coherently at its final echo. Without relaxation, the hyperecho in this
# example restores the full excitation amplitude; the plain 60-degree train
# retains a much smaller observable echo, with magnetization remaining in
# other orders.
from blochsim.simulators import FSESimulator, HyperechoSimulator

hyper = HyperechoSimulator(flip=torch.full((5,), 60.0), ESP=10.0, repetitions=1)
plain = FSESimulator(flip=torch.full((11,), 60.0), ESP=10.0, repetitions=1)
no_relaxation = dict(T1=1e8, T2=1e8)
print(
    hyper.simulate(**no_relaxation).abs()[-1], plain.simulate(**no_relaxation).abs()[-1]
)

# %%
# Stimulated echo
# ---------------
#
# With the timings and gradient shifts in the following example, three
# 90-degree pulses at 0, TE/2 and TE/2 + TM yield a spin echo at TE and a
# stimulated echo at TE + TM. Both have half the initial transverse amplitude
# before relaxation. The stimulated-echo pathway stores magnetization along
# the longitudinal axis during TM, where it is attenuated by T1 rather than T2.
import math

from blochsim.simulators import StimulatedEchoSimulator

spin_echo, stimulated = StimulatedEchoSimulator(flip=90.0, TE=20.0, TM=100.0).simulate(
    T1=1000.0, T2=80.0
)
print(f"{spin_echo.abs():.4f} {0.5 * math.exp(-20.0 / 80.0):.4f}")
print(f"{stimulated.abs():.4f} {0.5 * math.exp(-20.0 / 80.0 - 100.0 / 1000.0):.4f}")

# %%
# Specification
# -------------
#
# .. code-block:: text
#
#    With blochsim's shipped simulators, compare the SPGR steady state with the
#    last shot of a FLASH train; the bSSFP off-resonance profile with the last
#    shot of a TrueFISP train; the fmSSFP sweep mean with the bSSFP bands.
#    Show a hybrid-state train for two T2 values, a hyperecho against a plain
#    60-degree train without relaxation, and the spin and stimulated echoes of
#    three 90-degree pulses against their closed forms.
