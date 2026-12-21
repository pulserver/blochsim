"""
==================
7. Custom operator
==================

In Lessons 2 and 3, we constructed sequences with built-in operators.
Here we implement two operators by composing existing ones: a T2 preparation
and an idealized double-echo steady-state readout. Both can be used in custom
signal models without modifying the simulation kernels.

**Learning objectives**

- Compose a T2 preparation using the ``@`` operator.
- Include the preparation in the layout of a signal model.
- Implement a readout that samples two coherence pathways per repetition.
- Compare the resulting signals with analytical or built-in models.

Previous: :doc:`06-description-based-simulation`.
"""

from dataclasses import replace
from blochsim.operators import Refocusing
from blochsim import EventHandlers
from blochsim.operators import (
    CrushedRefocusing,
    Excitation,
    IdealInversion,
    SampleEchoCenter,
    SampleThenShift,
)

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
# A T2 preparation introduces transverse-relaxation weighting before
# excitation for imaging. It rotates longitudinal magnetization into the
# transverse plane, refocuses it after TE_prep/2, and rotates the remaining
# transverse magnetization back along the longitudinal axis at TE_prep.
# Spoiling removes residual transverse coherence.
#
# Compose the preparation from existing operators using ``@``. This ideal
# example uses a refocusing pulse without crushers and models
# only RF rotations and free precession before the final spoiler. In an
# actual spin-echo preparation, matched crushers around a 180-degree pulse
# preserve the desired spin echo while suppressing unwanted pathways; they
# are not inherently spoiling the desired echo.
import torch

from blochsim.operators import Wait, SpoilTransverse, Operator


class T2Preparation(Operator):
    """A T2 preparation followed by ideal spoiling."""

    def __init__(self, echo_time_s, *, spoil_s=2e-3):
        half = 0.5 * echo_time_s
        super().__init__(
            Excitation(0.5 * torch.pi),
            Wait(half),
            Refocusing(torch.pi, 0.5 * torch.pi),
            Wait(half),
            Excitation(-0.5 * torch.pi),
            Wait(spoil_s),
            SpoilTransverse(),
        )


# %%
# Preparation in a sequence
# -------------------------
#
# Include the preparation in the layout before the FSE excitation.
# The subsequent echo train starts from the prepared longitudinal
# magnetization. We extend the FSE model from Lesson 3 with the additional
# preparation parameters:
from blochsim import EPGModel


SPOIL_S = 2e-3


class T2PreparedFSE(EPGModel):
    properties = {"T1": None, "T2": None, "M0": 1.0, "B1": 1.0}
    handlers = EventHandlers(
        excitation=Excitation,
        refocusing=CrushedRefocusing,
        readout=SampleEchoCenter,
        inversion=IdealInversion,
    )
    states = 8

    def layout(self, *, TE_prep, ESP, ETL):
        prep_s = TE_prep * 1e-3
        start_s = prep_s + SPOIL_S
        spacing_s = ESP * 1e-3
        parts = [
            T2Preparation(prep_s, spoil_s=SPOIL_S),
            (start_s, self.handlers.excitation(0.5 * torch.pi, 0.5 * torch.pi)),
        ]
        for index in range(ETL):
            echo_s = start_s + (index + 1) * spacing_s
            parts.append((echo_s - 0.5 * spacing_s, self.handlers.refocusing(torch.pi)))
            parts.append((echo_s, self.handlers.readout()))
        return parts


# %%
# Contrast weighting
# ------------------
#
# Vary the preparation duration TE_prep and compare attenuation of the first
# echo with the ideal factor exp(-TE_prep/T2). Times are in milliseconds:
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
# operator includes a finite wait after the tip-up pulse. During that wait,
# longitudinal recovery partly offsets the preparation's attenuation, especially
# for longer preparation times.
#
# Signal sampling
# ---------------
#
# The readout operators distinguish the FID-like and echo-like coherence
# pathways in an unbalanced steady-state train. Sampling before an EPG
# gradient shift measures the current observable transverse order; sampling
# after the shift selects a different order that may include coherences
# generated by earlier RF pulses. These signals have different relaxation
# weighting.
#
# blochsim ships these as :class:`~blochsim.operators.SampleThenShift` and
# :class:`~blochsim.operators.ShiftThenSample`. Recording both gives an idealized double-echo steady-state (DESS) model,
# with one instantaneous EPG shift between the samples. This does not model
# the finite echo times and gradient durations of a scanner acquisition.
from blochsim.operators import ShiftOrder, Sample


class DualReadout(Operator):
    """Sample before and after a configuration-order shift."""

    def __init__(self, phase_rad=0.0, *, duration_s=0.0, role=None, is_echo=True):
        super().__init__(
            Sample(phase_rad), ShiftOrder(), Sample(phase_rad), Wait(duration_s)
        )


# %%
# Use the custom DESS operator as the readout handler.
# Each repetition contains an excitation, the two samples and the remaining
# recovery interval:


FLIP, TR, REPETITIONS = 30.0, 20.0, 64


class DESS(EPGModel):
    _protocol_repetitions = True
    properties = {"T1": None, "T2": None, "M0": 1.0, "B1": 1.0}
    handlers = EventHandlers(excitation=Excitation, readout=DualReadout)
    states = 24

    def layout(self, *, flip, TR):
        return [
            self.handlers.excitation(torch.deg2rad(torch.as_tensor(flip))),
            self.handlers.readout(duration_s=TR * 1e-3),
        ]


# %%
# Compare the two samples with the corresponding FISP and PSIF signals.
# The three models use the same excitation and timing; they differ only
# in their choice of readout handler:
from blochsim.operators import ShiftThenSample


class SSFPFid(DESS):
    handlers = replace(DESS.handlers, readout=SampleThenShift)


class SSFPEcho(DESS):
    handlers = replace(DESS.handlers, readout=ShiftThenSample)


def played(sequence, T1=1000.0):
    train = sequence(flip=FLIP, TR=TR, repetitions=REPETITIONS)
    return train(T1=T1, T2=T2)


both = played(DESS)
fid, echo = both[..., 0::2], both[..., 1::2]
print(
    f"first sample against SampleThenShift:   {(fid - played(SSFPFid)).abs().max():.1e}"
)
print(
    f"second sample against ShiftThenSample: {(echo - played(SSFPEcho)).abs().max():.1e}"
)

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
# Exercise
# --------
#
# Compose a T2 preparation from excitation, two waits, uncrushed refocusing,
# tip-up, a short wait and a spoiler. Insert it before an FSE train and
# compare the first echo with the ideal T2 weighting.
#
# Compose a DESS readout with two samples separated by an EPG shift, followed
# by a wait. Use it in a steady-state signal model (30 degrees, TR = 20 ms)
# and compare its samples with the built-in FISP and PSIF readouts.

# %%
# Custom state transitions
# ------------------------
#
# A custom operator can also implement its own differentiable PyTorch
# transformation on the magnetization. Here a simple attenuation factor
# scales both transverse configurations before the readout. The extra tissue
# parameter is declared by the model rather than by the native engine.
from blochsim.operators import Operator


class Attenuation(Operator):
    def __call__(self, magnetization, tissue):
        factor = tissue["attenuation"][..., None]
        return replace(
            magnetization,
            Fplus=magnetization.Fplus * factor,
            Fminus=magnetization.Fminus * factor,
        )


class AttenuatedSample(Operator):
    def __init__(self):
        super().__init__(Attenuation(), Sample())


class AttenuatedGRE(EPGModel):
    properties = {"T1": None, "T2": None, "attenuation": None}
    handlers = EventHandlers(readout=AttenuatedSample)
    states = 1

    def layout(self, *, TE):
        return [
            self.handlers.excitation(torch.pi / 2),
            Wait(TE * 1e-3),
            self.handlers.readout(),
        ]


model = AttenuatedGRE(TE=20.0)
tissue = dict(T1=1000.0, T2=80.0, attenuation=torch.tensor([0.5, 1.0]))
signal = model(**tissue)
jacobian = model.jacobian("attenuation", **tissue)
print(signal.abs())
print(jacobian.abs())

# %%
# The amplitude is the attenuation factor times exp(-TE/T2); its derivative
# with respect to the factor is exp(-TE/T2). The native-only compositions above
# use the fused engine. Mixed graphs pass the full magnetization state between
# native segments and custom PyTorch operations. See :doc:`/api/extensions` for the
# supported physical effects and execution settings.
