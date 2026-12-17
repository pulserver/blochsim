"""
====================
T1 mapping sequences
====================

You simulate the inversion-recovery family that T1 is measured with:
inversion recovery, Look-Locker, MOLLI, MPRAGE, MPnRAGE and IR-TrueFISP, and
the double-angle B1 map a variable flip angle method needs. Two closed forms
are checked against the EPG trains they describe: Look-Locker against a
spoiled gradient echo train, and IR-TrueFISP against a balanced one.

**Learning objectives**

- Choose the shipped simulator for an inversion-recovery T1 measurement.
- Relate the apparent recovery of a Look-Locker train to T1.
- Check a closed form against an event-by-event EPG simulation.
- Read the WM-GM contrast of an MPRAGE against its inversion time.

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
# The reference method inverts the magnetization and reads it once per
# inversion time, with a long TR so that every inversion starts from
# equilibrium. The signal is :math:`M_0 (1 - 2 e^{-T_I/T_1})`.
# :class:`~blochsim.simulators.InversionRecoverySimulator` is that closed form.
# Three tissues at 3 T:
import torch

from blochsim.simulators import InversionRecoverySimulator

T1 = torch.tensor([830.0, 1330.0, 4000.0])  # ms
TI = torch.linspace(10.0, 5000.0, 100)
inversion_recovery = InversionRecoverySimulator(TI=TI).simulate(T1=T1)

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
# :class:`~blochsim.simulators.LookLockerSimulator` is that closed form.
# :class:`~blochsim.simulators.FLASHSimulator` plays the same train event by
# event with the extended phase graph, here with instantaneous pulses so that
# the two describe the same sequence:
import math

from blochsim.simulators import FLASHSimulator, LookLockerSimulator

FLIP, TR, SHOTS = 6.0, 4.0, 1000
times = TR * torch.arange(SHOTS)
look_locker = LookLockerSimulator(flip=FLIP, TR=TR, TI=times).simulate(T1=T1)
train = FLASHSimulator(
    flip=FLIP, TR=TR, TE=0.0, nshots=SHOTS, inversion="ideal", pulse_duration=0.0
)
flash = train.simulate(T1=T1, T2=80.0)
error = (flash.abs() - look_locker.abs()).abs().max() / look_locker.abs().max()
print(f"largest difference: {error:.1e}")

apparent = 1.0 / (1.0 / T1 - math.log(math.cos(math.radians(FLIP))) / TR)
for name, t1, t1_star in zip(TISSUES, T1, apparent, strict=True):
    print(f"{name:12s} T1 = {t1:6.0f} ms, T1* = {t1_star:6.0f} ms")

# %%
# The analytical and event-based models agree under the same ideal assumptions.
# Now use FLASH's default 1 ms windowed-sinc RF pulse and TE = 2 ms rather
# than an instantaneous excitation and TE = 0. The sample occurs 2.5 ms
# after each nominal pulse start (half the pulse duration plus TE); finite RF
# duration and transverse relaxation can also change the signal.
shaped = FLASHSimulator(flip=FLIP, TR=TR, TE=2.0, nshots=SHOTS, inversion="ideal")
shaped = shaped.simulate(T1=T1, T2=80.0)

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
ax.plot([], [], "o", ms=3, mfc="none", color=MUTED, label="FLASH, shaped pulses")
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
# :class:`~blochsim.simulators.MOLLISimulator` takes the readouts per block and
# the recovery between blocks; the blocks are concatenated:
from blochsim.simulators import MOLLISimulator

molli = MOLLISimulator(flip=35.0, TR=2.5, readouts=(40, 40, 40), recovery=800.0)
blocks = molli.simulate(T1=T1)
print(blocks.shape)

# %%
# MPRAGE and MPnRAGE
# ------------------
#
# MPRAGE uses an inversion-prepared spoiled gradient-echo train for T1-weighted
# imaging. Signal near the centre of k-space has a strong influence on image
# contrast. :class:`~blochsim.simulators.MPRAGESimulator` models the selected
# centre sample: ``TI`` is the interval from inversion to that sample and
# ``TRspgr`` is the spacing within the readout train. We vary TI while keeping
# the other parameters fixed.
from blochsim.simulators import MPRAGESimulator

inversion_times = torch.linspace(700.0, 2000.0, 27)
mprage = torch.stack(
    [
        MPRAGESimulator(TI=ti, flip=8.0, TRspgr=7.0, nshots=176).simulate(T1=T1)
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
# this sign. :class:`~blochsim.simulators.MPnRAGESimulator` models a related
# inversion-prepared spoiled train but records every shot, providing a
# Look-Locker-like recovery series for mapping. Its ``TI`` is the delay from
# inversion to the first excitation and its shot spacing is ``TR``. Neither
# model includes the image encoding itself.
from blochsim.simulators import MPnRAGESimulator

mpnrage = MPnRAGESimulator(nshots=500, flip=5.0, TR=7.0).simulate(T1=T1)
print(mpnrage.shape)

# %%
# IR-TrueFISP
# -----------
#
# A balanced train after an inversion, prepared by an alpha/2 pulse, recovers
# towards the bSSFP steady state along close to one exponential whose rate
# mixes R1 and R2 by the flip angle (Schmitt et al.); T1, T2 and M0 follow
# from its three parameters. :class:`~blochsim.simulators.IRbSSFPSimulator` is
# that single exponential; :class:`~blochsim.simulators.TrueFISPSimulator`
# plays the train:
from blochsim.simulators import IRbSSFPSimulator, TrueFISPSimulator

readouts = 4.5 * torch.arange(600)
schmitt = IRbSSFPSimulator(flip=45.0, TI=readouts).simulate(T1=1000.0, T2=100.0)
balanced = TrueFISPSimulator(
    flip=45.0, TR=4.5, nshots=600, pulse_duration=0.0, inversion="ideal"
).simulate(T1=1000.0, T2=100.0)
error = (balanced.abs() - schmitt.abs()).abs().max() / schmitt.abs().max()
print(f"largest difference: {error:.1e}")

# %%
# For this on-resonance example the largest magnitude difference is about
# 1.5% of the peak analytical signal. The exponential is an approximation;
# its suitability for fitting depends on the acquisition and the tolerated
# parameter bias.
#
# B1 for variable flip angles
# ---------------------------
#
# Methods that fit T1 from several flip angles need the actual flip, so they
# come with a B1 map. The double-angle method takes two images at
# :math:`\alpha` and :math:`2\alpha` with full recovery; the ratio of the signed second to first signal is
# :math:`2\cos\alpha`. :class:`~blochsim.simulators.DoubleAngleSimulator`
# returns the two signals, and the ratio recovers B1:
from blochsim.simulators import DoubleAngleSimulator

B1 = torch.tensor([0.8, 1.0, 1.2])
pair = DoubleAngleSimulator(flip=(60.0, 120.0)).simulate(B1=B1)
recovered = torch.rad2deg(torch.acos(pair[:, 1] / (2 * pair[:, 0]))) / 60.0
print(recovered)

# %%
# Specification
# -------------
#
# .. code-block:: text
#
#    With blochsim's shipped simulators, simulate inversion recovery,
#    Look-Locker (6 degrees, TR 4 ms) and an EPG FLASH train behind an ideal
#    inversion for white matter, grey matter and CSF; check the Look-Locker
#    closed form against the FLASH train and print T1*. Then simulate MOLLI
#    (3 blocks of 40), MPRAGE over TI 700-2000 ms, MPnRAGE, IR-TrueFISP against
#    a TrueFISP train behind an ideal inversion, and recover B1 from a
#    double-angle pair.
