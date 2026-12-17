"""
============================================
Water-fat, diffusion, perfusion and exchange
============================================

You simulate the shipped contrasts that are not relaxation: the chemical
shift of fat in a multi-echo gradient echo, with and without an inversion
that nulls it; Gaussian diffusion; the arterial spin labelling difference
signal; and a CEST Z-spectrum, by Bloch-McConnell simulation and by its
Lorentzian approximation.

**Learning objectives**

- Read the in-phase and opposed-phase echoes of water and fat at 3 T.
- Null fat with an inversion time from its T1.
- Simulate diffusion weighting, perfusion kinetics and a Z-spectrum with the
  shipped closed forms and the Bloch-McConnell simulator.

Prerequisites: Course lessons :doc:`../01-framework/01-first-simulation` and
:doc:`../01-framework/04-closed-form-signal-model`.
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
# sphinx_gallery_end_ignore

# %%
# Water and fat
# -------------
#
# The main fat peak sits about 3.4 ppm below water, 434 Hz at 3 T, so water
# and fat dephase and rephase with a period of about 2.3 ms. Fat has several
# peaks; :class:`~blochsim.simulators.MultiGradientEchoSimulator` uses a
# six-peak spectrum, so the opposed-phase dips are not perfectly sharp. At
# three fat fractions:
import torch

from blochsim.simulators import MultiGradientEchoSimulator

TE = torch.linspace(0.0, 8.0, 161)  # ms
fat_fraction = torch.tensor([0.0, 0.2, 0.5])
echoes = MultiGradientEchoSimulator(TE=TE, field_strength=3.0).simulate(
    fat_fraction=fat_fraction, T2star=30.0
)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
for row, fraction in enumerate(fat_fraction):
    ax.plot(
        TE, echoes[row].abs(), color=SERIES[row], label=f"fat fraction {fraction:.1f}"
    )
ax.set(xlabel="TE (ms)", ylabel="|signal| (a.u.)", ylim=(0, None))
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# An inversion nulls a tissue at :math:`T_I = T_1 \ln 2`, so with fat's short
# T1 (about 300 ms at 3 T) it removes fat before the echoes, the principle of
# STIR. :class:`~blochsim.simulators.MultiGradientEchoSimulator` with ``TI`` gives
# each echo after each inversion time; ``TI`` and ``TE`` are flattened grids:
import math

from blochsim.simulators import MultiGradientEchoSimulator

FAT_T1 = 300.0
null = FAT_T1 * math.log(2)
fat_only = MultiGradientEchoSimulator(TI=[null], TE=[1.15]).simulate(
    T1=900.0, fat_T1=FAT_T1, fat_fraction=1.0
)
water_only = MultiGradientEchoSimulator(TI=[null], TE=[1.15]).simulate(
    T1=900.0, fat_T1=FAT_T1, fat_fraction=0.0
)
print(
    f"TI = {null:.0f} ms: fat {fat_only.abs().item():.1e}, water {water_only.abs().item():.3f}"
)

# %%
# Diffusion
# ---------
#
# Gaussian diffusion attenuates a diffusion-weighted echo by
# :math:`e^{-bD}` (Stejskal-Tanner).
# :class:`~blochsim.simulators.DiffusionSimulator` takes the b-values in
# s/mm² and D in µm²/ms, here for white matter and CSF:
from blochsim.simulators import DiffusionSimulator

b = torch.linspace(0.0, 3000.0, 31)
D = torch.tensor([0.7, 3.0])
attenuation = DiffusionSimulator(b=b).simulate(D=D)
print(attenuation[:, -1], torch.exp(-b[-1] * D * 1e-3))

# %%
# Perfusion
# ---------
#
# Arterial spin labelling subtracts a labelled image from a control. The
# difference rises when labelled blood arrives, after the transit time, and
# decays with T1 once labelling stops.
# :class:`~blochsim.simulators.ASLSimulator` is the general kinetic model, here
# pseudo-continuous labelling of 1.8 s at three flows:
from blochsim.simulators import ASLSimulator

t = torch.linspace(0.0, 5000.0, 251)  # ms from the start of labelling
CBF = torch.tensor([20.0, 40.0, 60.0])  # ml/100 g/min
difference = ASLSimulator(t=t, tau=1800.0).simulate(CBF=CBF, ATT=1200.0, T1=1400.0)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
for row, flow in enumerate(CBF):
    ax.plot(t, 1e3 * difference[row], color=SERIES[row], label=f"CBF {flow:.0f}")
ax.axvline(1200.0, color=MUTED, lw=0.5, ls="--")
ax.axvline(1800.0 + 1200.0, color=MUTED, lw=0.5, ls="--")
ax.set(xlabel="time from labelling start (ms)", ylabel="ΔM / M0 × 1000")
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The dashed lines are the arrival of the first and of the last labelled
# blood. The difference is about a percent of M0 or less, which is why ASL is
# averaged over many pairs.
#
# Chemical exchange
# -----------------
#
# A saturation pulse at the resonance of an exchanging pool, such as amide
# protons at +3.5 ppm, saturates that pool, and exchange carries the
# saturation to water. Sweeping the saturation frequency gives the
# Z-spectrum. :class:`~blochsim.simulators.CESTSimulator` solves the
# Bloch-McConnell equations for it; the shifts of its pools are in Hz:
from blochsim.simulators import CESTSimulator, LorentzianSimulator

offsets = torch.linspace(-6.0, 6.0, 121)  # ppm
HZ_PER_PPM = 127.7  # at 3 T
spectrum = CESTSimulator(offsets=offsets, B1sat=1.0, pulse_duration=100.0).simulate(
    T1=1300.0,
    T2=75.0,
    poolB_fraction=0.003,
    poolB_exchange=100.0,
    poolB_T1=1300.0,
    poolB_T2=10.0,
    poolB_shift=3.5 * HZ_PER_PPM,
)

# %%
# :class:`~blochsim.simulators.LorentzianSimulator` describes a spectrum as
# equilibrium minus one Lorentzian line per pool, the model Z-spectra are
# usually fitted with. Two lines, water and amide:
lines = LorentzianSimulator(2, offsets=offsets).simulate(
    pool1_amplitude=1.0,
    pool1_width=1.1,
    pool1_shift=0.0,
    pool2_amplitude=0.023,
    pool2_width=1.0,
    pool2_shift=3.5,
)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
ax.plot(offsets, spectrum, color=SERIES[0], label="Bloch-McConnell")
ax.plot(offsets, lines, "--", color=SERIES[1], label="two Lorentzians")
ax.set(xlabel="saturation offset (ppm)", ylabel="Z = M / M0", ylim=(None, 1.05))
ax.invert_xaxis()
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The line amplitudes and widths here are read off the simulated spectrum by
# hand, not fitted. Below about 0.5 ppm a single 100 ms block pulse rotates
# the water magnetization rather than saturating it, which no Lorentzian
# describes.
#
# Specification
# -------------
#
# What this example did, stated the way you would ask an agent for it:
#
# .. code-block:: text
#
#    With blochsim's shipped simulators, plot multi-echo gradient-echo
#    magnitudes at 3 T for fat fractions 0, 0.2 and 0.5; null fat with an
#    inversion at fat T1 ln 2; check diffusion attenuation against exp(-bD);
#    plot pCASL difference curves for three CBF values; and compare a
#    Bloch-McConnell Z-spectrum with an amide pool at +3.5 ppm to a
#    two-Lorentzian spectrum.
