"""
===========================
T1 and B1 mapping sequences
===========================

This example covers inversion recovery, Look-Locker, MOLLI, MPRAGE,
MPnRAGE and IR-bSSFP for T1 mapping, followed by double-angle B1 mapping.
We compare the analytical Look-Locker and IR-bSSFP expressions with spoiled
and balanced event-based signal models, respectively.

**Learning objectives**

- Select a signal model for an inversion-recovery acquisition.
- Relate the apparent recovery of a Look-Locker train to T1.
- Check a closed form against an event-by-event EPG simulation.
- Evaluate MPRAGE white- and grey-matter contrast as a function of inversion time.
- Estimate B1 using the double-angle method.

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
TISSUES = ("white matter", "grey matter", "CSF")
# sphinx_gallery_end_ignore

# %%
# Inversion recovery
# ------------------
#
# In conventional inversion recovery, invert the magnetization and sample it once per
# inversion time, with a long TR so that every inversion starts from
# equilibrium. The signal is :math:`M_0 (1 - 2 e^{-T_I/T_1})`.
# :class:`~blochsim.models.InversionRecoveryModel` is that closed form.
# Three tissues at 3 T:
import torch

from blochsim.models import InversionRecoveryModel

T1 = torch.tensor([830.0, 1330.0, 4000.0])  # ms
TI = torch.linspace(10.0, 5000.0, 100)
inversion_recovery = InversionRecoveryModel(TI=TI)(T1=T1)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
for row, name in enumerate(TISSUES):
    ax.plot(TI, inversion_recovery[row], color=SERIES[row], label=name)
ax.axhline(0.0, color=MUTED, lw=0.5)
ax.set(xlabel="TI (ms)", ylabel="signal (a.u.)")
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Under perfect inversion and full initial recovery, the signed signal crosses
# zero at :math:`T_I = T_1 \ln 2`. Sampling each inversion time in a separate
# experiment with long recovery makes this method relatively time-consuming.
#
# Look-Locker
# -----------
#
# A Look-Locker sequence reads the whole recovery after one inversion with a
# train of small flip angles. Each pulse takes away a fraction
# :math:`1 - \cos\alpha` of the longitudinal magnetization, so the recovery is
# faster than T1 and settles below :math:`M_0`, at the apparent rate
#
# .. math::
#
#    \frac{1}{T_1^*} = \frac{1}{T_1} - \frac{\ln\cos\alpha}{T_R}.
#
# :class:`~blochsim.models.LookLockerModel` is that closed form.
# :class:`~blochsim.models.SPGRTrainModel` models the same train event by
# event with the extended phase graph, here with instantaneous pulses so that
# the two describe the same sequence:
import math

from blochsim.models import SPGRTrainModel, LookLockerModel

FLIP, TR, SHOTS = 6.0, 4.0, 1000
times = TR * torch.arange(SHOTS)
look_locker = LookLockerModel(flip=FLIP, TR=TR, TI=times)(T1=T1)
train = SPGRTrainModel(
    flip=FLIP, TR=TR, TE=0.0, nshots=SHOTS, inversion="ideal", pulse_duration=0.0
)
flash = train(T1=T1, T2=80.0)
error = (flash.abs() - look_locker.abs()).abs().max() / look_locker.abs().max()
print(f"largest difference: {error:.1e}")

apparent = 1.0 / (1.0 / T1 - math.log(math.cos(math.radians(FLIP))) / TR)
for name, t1, t1_star in zip(TISSUES, T1, apparent, strict=True):
    print(f"{name:12s} T1 = {t1:6.0f} ms, T1* = {t1_star:6.0f} ms")

# %%
# The analytical and event-based models agree under the same ideal assumptions.
# Now use SPGR's default 1 ms windowed-sinc RF pulse and TE = 2 ms rather
# than an instantaneous excitation and TE = 0. The sample occurs 2.5 ms
# after each nominal pulse start (half the pulse duration plus TE); finite RF
# duration and transverse relaxation can also change the signal.
shaped = SPGRTrainModel(flip=FLIP, TR=TR, TE=2.0, nshots=SHOTS, inversion="ideal")
shaped = shaped(T1=T1, T2=80.0)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
for row, name in enumerate(TISSUES):
    ax.plot(times, look_locker[row].abs(), color=SERIES[row], label=name)
    ax.plot(
        times[::50] + 2.5,
        shaped[row, ::50].abs(),
        "o",
        ms=3,
        mfc="none",
        color=SERIES[row],
    )
ax.plot([], [], "o", ms=3, mfc="none", color=MUTED, label="SPGR, shaped pulses")
ax.set(xlabel="time after inversion (ms)", ylabel="|signal| (a.u.)", ylim=(0, None))
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# MOLLI
# -----
#
# MOLLI, used for the heart, reads the recovery in short Look-Locker blocks
# separated by free recovery, so that each block fits in a diastole.
# :class:`~blochsim.models.MOLLIModel` takes the readouts per block and
# the recovery between blocks; the blocks are concatenated:
from blochsim.models import MOLLIModel

molli = MOLLIModel(flip=35.0, TR=2.5, readouts=(40, 40, 40), recovery=800.0)
blocks = molli(T1=T1)
print(blocks.shape)

# %%
# MPRAGE and MPnRAGE
# ------------------
#
# MPRAGE uses an inversion-prepared spoiled gradient-echo train for T1-weighted
# imaging. Signal near the centre of k-space has a strong influence on image
# contrast. :class:`~blochsim.models.MPRAGEModel` models the selected
# centre sample: ``TI`` is the interval from inversion to that sample and
# ``TR`` is the spacing within the readout train. We vary TI while keeping
# the other parameters fixed.
from blochsim.models import MPRAGEModel

inversion_times = torch.linspace(700.0, 2000.0, 27)
mprage = torch.stack(
    [
        MPRAGEModel(TI=ti, flip=8.0, TR=7.0, nshots=176)(T1=T1)
        for ti in inversion_times.tolist()
    ],
    dim=-1,
).real

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
for row, name in enumerate(TISSUES):
    ax.plot(inversion_times, mprage[row], color=SERIES[row], label=name)
ax.plot(inversion_times, mprage[0] - mprage[1], "--", color=MUTED, label="WM - GM")
ax.axhline(0.0, color=MUTED, lw=0.5)
ax.set(xlabel="TI (ms)", ylabel="centre sample (a.u.)")
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The plotted signed centre sample shows distinct tissue contrast, including
# negative signal before CSF crosses zero. A magnitude image would discard
# this sign. Use the same class for MPnRAGE, with ``sampled="all"`
# to acquire every shot and ``reference=0`` to measure TI to the first
# excitation. The resulting Look-Locker-like recovery series can be used
# for mapping. The signal model does not include image encoding.
mpnrage = MPRAGEModel(TI=0.0, flip=5.0, TR=7.0, nshots=500, reference=0, sampled="all")(
    T1=T1
)
print(mpnrage.shape)

# %%
# IR-bSSFP
# -----------
#
# A balanced train after an inversion, prepared by an alpha/2 pulse, recovers
# towards the bSSFP steady state along close to one exponential whose rate
# mixes R1 and R2 by the flip angle (Schmitt et al.); T1, T2 and M0 follow
# from its three parameters. :class:`~blochsim.models.IRbSSFPModel` is
# that single exponential; :class:`~blochsim.models.bSSFPTrainModel`
# evaluates the sequence event by event:
from blochsim.models import IRbSSFPModel, bSSFPTrainModel

readouts = 4.5 * torch.arange(600)
schmitt = IRbSSFPModel(flip=45.0, TI=readouts)(T1=1000.0, T2=100.0)
balanced = bSSFPTrainModel(
    flip=45.0, TR=4.5, nshots=600, pulse_duration=0.0, inversion="ideal"
)(T1=1000.0, T2=100.0)
error = (balanced.abs() - schmitt.abs()).abs().max() / schmitt.abs().max()
print(f"largest difference: {error:.1e}")

# %%
# For this on-resonance example the largest magnitude difference is about
# 1.5% of the peak analytical signal. The exponential is an approximation;
# its suitability for fitting depends on the acquisition and the tolerated
# parameter bias.
#
# B1 mapping: double-angle method
# -------------------------------
#
# Variable-flip-angle T1 mapping requires the actual flip angle; it can be
# estimated independently using a B1 map. The double-angle method acquires
# two images at
# :math:`\alpha` and :math:`2\alpha` with full recovery; the ratio of the signed second to first signal is
# :math:`2\cos\alpha`. :class:`~blochsim.models.DoubleAngleModel`
# returns the two signals, and the ratio recovers B1:
from blochsim.models import DoubleAngleModel

B1 = torch.tensor([0.8, 1.0, 1.2])
pair = DoubleAngleModel(flip=(60.0, 120.0))(B1=B1)
recovered = torch.rad2deg(torch.acos(pair[:, 1] / (2 * pair[:, 0]))) / 60.0
print(recovered)
