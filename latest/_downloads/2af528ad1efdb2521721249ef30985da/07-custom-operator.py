"""
==================
7. Custom operator
==================

In lessons 2 and 3 you wrote sequences from the operators that ship with blochsim.
In this lesson you write two operators of your own: a T2 preparation, and a
readout that records two samples in one repetition. An operator is a Python
function that returns events, and ``@`` composes operators into one. No kernel
changes, and the new operators work in any simulator.

**Learning objectives**

- Write a preparation by composing the shipped operators with ``@``.
- Play it from the layout of a simulator.
- Write a readout that takes two samples per repetition.
- Check an operator against a closed form or a shipped sequence.

Previous: :doc:`06-description-based-simulation`.
"""

from dataclasses import replace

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
# Preparation
# -----------
#
# A T2 preparation weights the magnetization by its transverse decay before the
# readout. It tips the magnetization into the transverse plane, lets it decay
# for the echo time TE_prep around a refocusing pulse, tips what is left back
# along z, and spoils whatever did not come back.
#
# Compose the preparation from existing operators using ``@``. This ideal
# example uses an uncrushed refocusing pulse (``crushed=False``) and models
# only RF rotations and free precession before the final spoiler. In an
# actual spin-echo preparation, matched crushers around a 180-degree pulse
# preserve the desired spin echo while suppressing unwanted pathways; they
# are not inherently spoiling the desired echo.
import torch

from blochsim.sequence import Delay, Excitation, Refocusing, Spoil


def t2_preparation(echo_time_s, *, spoil_s=2e-3):
    """A T2 preparation of duration ``echo_time_s``, then a spoiler."""
    half = 0.5 * echo_time_s
    return (
        Excitation(0.5 * torch.pi)
        @ Delay(half)
        @ Refocusing(torch.pi, 0.5 * torch.pi, crushed=False)
        @ Delay(half)
        @ Excitation(-0.5 * torch.pi)
        @ Delay(spoil_s)
        @ Spoil()
    )


# %%
# Preparation in a sequence
# -------------------------
#
# An operator goes into a layout like any other. The preparation leaves the
# weighted magnetization along z, and the fast spin echo that follows excites
# it as it would any other longitudinal magnetization. The class is the fast
# spin echo of lesson 3, with the preparation played first and the train
# placed after it:
from blochsim import SignalModel
from blochsim.sequence import REFOCUSED_OPERATORS

SPOIL_S = 2e-3


class T2PreparedFSE(SignalModel):
    properties = {"T1": "t1_ms", "T2": "t2_ms", "M0": "m0", "B1": "b1"}
    operators = REFOCUSED_OPERATORS
    states = 8

    def layout(self, *, TE_prep, ESP, ETL):
        prep_s = TE_prep * 1e-3
        start_s = prep_s + SPOIL_S
        spacing_s = ESP * 1e-3
        parts = [
            t2_preparation(prep_s, spoil_s=SPOIL_S),
            (start_s, self.operators.excitation(0.5 * torch.pi, 0.5 * torch.pi)),
        ]
        for index in range(ETL):
            echo_s = start_s + (index + 1) * spacing_s
            parts.append(
                (echo_s - 0.5 * spacing_s, self.operators.refocusing(torch.pi))
            )
            parts.append((echo_s, self.operators.readout()))
        return parts


# %%
# Contrast weighting
# ------------------
#
# Sweep TE_prep and compare the first echo with exp(-TE_prep / T2), which is
# what a T2 preparation is for. Times are in milliseconds:
T2 = torch.tensor([40.0, 80.0, 160.0])
prep_times = torch.linspace(0.0, 120.0, 13)

prepared = torch.stack(
    [
        T2PreparedFSE(TE_prep=float(te), ESP=5.0, ETL=1)(T1=1000.0, T2=T2)[..., 0].abs()
        for te in prep_times
    ],
    dim=-1,
)
weighting = prepared / prepared[:, :1]
expected = torch.exp(-prep_times / T2[:, None])
print(f"largest difference from exp(-TE/T2): {(weighting - expected).abs().max():.1e}")

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.42 * PAGE_WIDTH))
for row, t2 in enumerate(T2):
    ax.plot(
        prep_times,
        weighting[row],
        "o",
        ms=4,
        color=SERIES[row],
        label=f"T2 = {float(t2):.0f} ms",
    )
    ax.plot(prep_times, expected[row], color=SERIES[row], lw=1)
ax.plot([], [], color=MUTED, lw=1, label="exp(-TE/T2)")
ax.set(xlabel="TE_prep (ms)", ylabel="relative echo amplitude", ylim=(0, 1.05))
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The result differs slightly from the ideal exponential because the
# operator includes a finite delay after the tip-up pulse. During that delay,
# longitudinal recovery partly offsets the preparation's attenuation, especially
# for longer preparation times.
#
# AdcSample
# ---------
#
# The readout operators distinguish the FID-like and echo-like coherence
# pathways in an unbalanced steady-state train. Sampling before an EPG
# gradient shift measures the current observable transverse order; sampling
# after the shift selects a different order that may include coherences
# generated by earlier RF pulses. These signals have different relaxation
# weighting.
#
# blochsim ships these as :func:`~blochsim.sequence.FISPSample` and
# :func:`~blochsim.sequence.PSIFSample`. Recording both gives an idealized double-echo steady-state (DESS) model,
# with one instantaneous EPG shift between the samples. This does not model
# the finite echo times and gradient durations of a scanner acquisition.
from blochsim.sequence import DephasingGradient, AdcSample


def dess_readout(phase_rad=0.0, *, duration_s=0.0):
    """Two samples, with the winding between them, then a wait."""
    return (
        AdcSample(phase_rad)
        @ DephasingGradient()
        @ AdcSample(phase_rad)
        @ Delay(duration_s)
    )


# %%
# A handler named as a class attribute replaces the preset's operator for that
# kind of event, so the new readout is one line on top of
# ``UNBALANCED_OPERATORS``. The sequence is one excitation and one readout per
# repetition, with the repetition time as the readout's wait:
from blochsim.sequence import UNBALANCED_OPERATORS

FLIP, TR, REPETITIONS = 30.0, 20.0, 64


class DESS(SignalModel):
    properties = {"T1": "t1_ms", "T2": "t2_ms", "M0": "m0", "B1": "b1"}
    operators = UNBALANCED_OPERATORS
    operators = replace(SignalModel.operators, readout=dess_readout)
    states = 24

    def layout(self, *, flip, TR):
        return [
            self.operators.excitation(torch.deg2rad(torch.as_tensor(flip))),
            self.operators.readout(duration_s=TR * 1e-3),
        ]


# %%
# Check it against the shipped readouts. The first sample has to be what an
# FID train records and the second what an echo train records, since those are
# the same two samples taken one at a time. The readout handler is all that
# separates the three simulators:
from blochsim.sequence import FISPSample, PSIFSample


class SSFPFid(DESS):
    operators = replace(DESS.operators, readout=FISPSample)


class SSFPEcho(DESS):
    operators = replace(DESS.operators, readout=PSIFSample)


def played(sequence, T1=1000.0):
    train = sequence(flip=FLIP, TR=TR, repetitions=REPETITIONS)
    return train(T1=T1, T2=T2)


both = played(DESS)
fid, echo = both[..., 0::2], both[..., 1::2]
print(f"first sample against FISPSample:   {(fid - played(SSFPFid)).abs().max():.1e}")
print(f"second sample against PSIFSample: {(echo - played(SSFPEcho)).abs().max():.1e}")

# %%
# Both samples agree exactly with the corresponding single-sample sequences.
#
# The echo-like signal usually contains stronger contributions from pathways
# with extended transverse evolution. Its magnitude relative to the FID-like
# signal provides T2-sensitive contrast, but depends on T1, flip angle, TR
# and other modeled physics. Compute the ratio over T2 for three T1 values.
ratios = {}
for t1 in (600.0, 1000.0, 2000.0):
    recorded = played(DESS, t1)
    ratios[t1] = recorded[..., 1::2][:, -1].abs() / recorded[..., 0::2][:, -1].abs()

# sphinx_gallery_start_ignore
fig, axes = plt.subplots(
    2, 1, figsize=(0.8 * PAGE_WIDTH, 0.75 * PAGE_WIDTH), sharex=True
)
axes[0].plot(T2, fid.abs().reshape(-1), "o-", color=SERIES[0], label="FID")
axes[0].plot(T2, echo.abs().reshape(-1), "o-", color=SERIES[1], label="echo")
axes[0].set(ylabel="|signal| (a.u.)", title="two samples, T1 = 1000 ms", ylim=(0, None))
for row, (t1, ratio) in enumerate(ratios.items()):
    axes[1].plot(T2, ratio, "o-", color=SERIES[3 + row], label=f"T1 = {t1:.0f} ms")
axes[1].set(xlabel="T2 (ms)", ylabel="echo / FID", title="ratio")
for axis in axes:
    legend_outside(axis)
plt.show()
spread = max(float(r[0]) for r in ratios.values()) - min(
    float(r[0]) for r in ratios.values()
)
print(f"at T2 = 40 ms the ratio moves {spread:.2f} over a 3.3x range in T1")
# sphinx_gallery_end_ignore

# %%
# In this sweep the ratio increases with T2, with a weaker but nonzero T1
# dependence. Quantitative DESS fitting must account for the actual sequence
# timings, flip angle, relevant tissue parameters and other physics such as
# diffusion; the ratio is not a pure T2 measurement.
#
# Limits
# ------
#
# A preparation, a readout, or a shaped or per-channel pulse is built from the
# shipped operators and reaches the kernels unchanged.
#
# The event representation provides integer EPG shifts and one physical
# dephasing scale for the sequence. It does not represent arbitrary signed
# gradient moments or full gradient waveforms per event. A general
# velocity-encoding or diffusion-gradient model with independent moments would
# require extending the event representation and kernels.
#
# Specification
# -------------
#
# .. code-block:: text
#
#    Write two blochsim operators by composition with @. A T2 preparation:
#    90 degree pulse, wait TE/2, uncrushed 180 degree refocusing, wait TE/2,
#    -90 degree pulse, short wait, spoiler. Check the first echo of a spin echo
#    train that follows it against exp(-TE/T2). A DESS readout: sample, dephase,
#    sample, wait. Use it as the readout handler of a steady-state SignalModel
#    (30 degrees, TR 20 ms) and check its two samples against the shipped
#    FISPSample and PSIFSample.
