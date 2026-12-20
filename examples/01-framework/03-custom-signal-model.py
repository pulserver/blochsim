"""
=======================
3. Custom signal model
=======================

In Lesson 2, we built a minimal signal model using sequence operators.
Built-in models use the same interface. Here we implement two models:
a fast spin echo, compared with :class:`~blochsim.models.FSEModel`, and
a saturation recovery experiment, compared with its analytical signal equation.

**Learning objectives**

- Declare tissue properties, event handlers and simulation settings.
- Construct a sequence layout from acquisition parameters.
- Set the repetition duration and specify default tissue properties.
- Inspect the sequence description and calculate derivatives with respect to
  tissue and acquisition parameters.

Previous: :doc:`02-sequence-operators`. Next: :doc:`04-closed-form-signal-model`,
where we define a signal model directly from an analytical expression.
"""

# %%
# .. colab-link::
#    :needs_gpu: 0
#
#    !pip install blochsim matplotlib
#    !wget --quiet --no-clobber https://raw.githubusercontent.com/pulserver/blochsim/main/docs/figure_style.py

# sphinx_gallery_start_ignore
import warnings
from blochsim.sequence import EventHandlers
from blochsim.operators import (
    CrushedRefocusing,
    Excitation,
    IdealInversion,
    SampleEchoCenter,
    SampleThenSpoil,
)

import matplotlib.pyplot as plt

from figure_style import MUTED, PAGE_WIDTH, SERIES, legend_outside

warnings.filterwarnings("ignore")
TISSUES = ("white matter", "grey matter", "CSF")
# sphinx_gallery_end_ignore

# %%
# Class attributes
# ----------------
#
# A ``SignalModel`` subclass specifies its tissue parameters, event handlers
# and numerical defaults through class attributes:
#
# - ``properties``: the public tissue parameters, mapped to fields of
#   :class:`~blochsim.sequence.TissueProperties` (for example,
#   ``"T1": "t1_ms"``). Event-based models can also accept additional
#   supported properties, such as B0, when relevant to the physics.
# - ``tissue_defaults``: default values for tissue properties.
# - ``operators``: handlers for the different event types (Lesson 2).
# - ``states``: number of retained EPG orders. Set to ``None`` to select
#   the number from the sequence.
# - ``repetitions``: number of times to simulate the layout. The signal is
#   recorded from the final repetition.
#
# The keyword arguments of ``layout`` define the sequence parameters. Convert
# public values in milliseconds and degrees to seconds and radians when
# constructing the operators.
#
# Fast spin echo
# --------------
#
# A fast spin echo (FSE) train begins with an excitation pulse followed by
# a series of refocusing pulses. For constant echo spacing ESP, echo number
# n occurs at n × ESP, and the corresponding refocusing pulse is centered
# at (n − 1/2) × ESP (n starts at 1).
#
# Here we model the echo amplitudes, not the imaging gradients or spatial
# encoding. ``crushed_refocusing`` applies EPG shifts representing the
# crushers around each refocusing pulse. The readout samples the echo without
# introducing a gradient shift. The layout uses ``(offset_s, operator)``
# pairs to specify the pulse and readout times explicitly.
#
# The first repetition starts in equilibrium; the second begins with the
# magnetization remaining after the first train and the subsequent recovery.
# ``repetitions = 2`` records the second train, while ``repetition_s`` sets
# the total repetition duration (train plus recovery) in seconds. Two
# repetitions reproduce the simple ideal 90-degree excitation case but need
# not reach a steady state for imperfect excitation or residual pathways.
# Use ``repetitions="auto"`` or check convergence when that is important.
# ``per_event`` broadcasts a scalar phase to one value per refocusing pulse.
import torch

from blochsim import SignalModel


class FastSpinEcho(SignalModel):
    properties = {"T1": "t1_ms", "T2": "t2_ms", "M0": "m0", "B1": "b1"}
    handlers = EventHandlers(
        excitation=Excitation,
        refocusing=CrushedRefocusing,
        readout=SampleEchoCenter,
        inversion=IdealInversion,
    )
    states = 10
    repetitions = 2

    def layout(self, *, flip, ESP, phases=0.0, exc_flip=90.0, exc_phase=90.0, TR=1e6):
        angles = torch.deg2rad(torch.atleast_1d(torch.as_tensor(flip)))
        turns = torch.deg2rad(self.per_event(phases, angles))
        spacing_s = ESP * 1e-3
        parts = [
            (
                0.0,
                self.handlers.excitation(
                    torch.pi / 180.0 * exc_flip, torch.pi / 180.0 * exc_phase
                ),
            )
        ]
        for index in range(angles.shape[-1]):
            echo_s = (index + 1) * spacing_s
            parts.append(
                (
                    echo_s - 0.5 * spacing_s,
                    self.handlers.refocusing(angles[index], turns[index]),
                )
            )
            parts.append((echo_s, self.handlers.readout(turns[index])))
        return parts

    def repetition_s(self, played_s, **protocol):
        return protocol.get("TR", 1e6) * 1e-3


# %%
# The built-in :class:`~blochsim.models.FSEModel` also supports echo trains
# with different repetition times. Compare the two models at B1 = 0.7, with
# nominal 180-degree refocusing pulses reduced to 126 degrees:
from blochsim.models import FSEModel

protocol = dict(flip=torch.full((8,), 180.0), ESP=10.0, TR=3000.0)
T2 = torch.tensor([80.0, 110.0, 2000.0])
ours = FastSpinEcho(**protocol)(T1=830.0, T2=T2, B1=0.7)
shipped = FSEModel(**protocol)(T1=830.0, T2=T2, B1=0.7)
print(f"largest difference: {(ours - shipped).abs().max():.1e}")

# %%
# With one repetition, the initial magnetization is at equilibrium rather
# than recovering after a previous echo train. In this example the first
# train has a larger echo amplitude. The effect of previous repetitions
# generally grows as TR shortens relative to T1; it also depends on excitation
# and the retained coherence pathways.
once = FastSpinEcho(**protocol, repetitions=1)(T1=830.0, T2=T2, B1=0.7)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
echoes = range(1, 9)
ax.plot(echoes, shipped[0].abs(), color=MUTED, lw=1, label="FSEModel")
ax.plot(echoes, ours[0].abs(), "o", ms=4, color=SERIES[0], label="FastSpinEcho")
ax.plot(
    echoes, once[0].abs(), "s", ms=4, mfc="none", color=SERIES[1], label="played once"
)
ax.set(xlabel="echo", ylabel="|signal| (a.u.)", ylim=(0, None))
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Saturation recovery
# -------------------
#
# Each block starts with an ideal 90-degree saturation pulse and spoiling,
# which remove the initial longitudinal and transverse magnetization,
# respectively. After free recovery for TS, a low-flip-angle excitation and
# spoiled readout measure the recovered magnetization. With perfect saturation
# and an instantaneous readout, the signal is
#
# .. math::
#
#    S(T_S) = M_0 \sin\alpha \, \left(1 - e^{-T_S/T_1}\right),
#
# which serves as the reference for the simulation.
#
# Use ``sample_then_spoil`` as the readout handler. Build the saturation
# preparation with a 90-degree RF pulse and :class:`~blochsim.operators.SpoilTransverse`.
# Ideal spoiling after preparation and readout removes transverse coherence.
# One EPG order is therefore sufficient. In this instantaneous-readout model,
# the signal is independent of T2, so T2 need not be an estimation parameter.
from blochsim.operators import Wait, SpoilTransverse


class SaturationRecovery(SignalModel):
    properties = {"T1": "t1_ms", "M0": "m0", "B1": "b1"}
    tissue_defaults = {"T2": 100.0}
    handlers = EventHandlers(
        excitation=Excitation,
        refocusing=CrushedRefocusing,
        readout=SampleThenSpoil,
        preparation=Excitation,
        inversion=IdealInversion,
    )
    states = 1

    def layout(self, *, TS, flip):
        angle = torch.deg2rad(torch.as_tensor(flip))
        parts = []
        for wait_s in torch.as_tensor(TS) * 1e-3:
            parts += [
                self.handlers.preparation(torch.pi / 2),
                SpoilTransverse(),
                Wait(wait_s),
            ]
            parts += [self.handlers.excitation(angle), self.handlers.readout()]
        return parts


# %%
# Operators without explicit offsets are scheduled consecutively.
# The saturation time TS is the delay from the end of the preparation to
# the excitation pulse used to measure the recovered magnetization.
#
# Simulation
# ----------
#
# Evaluate the custom signal model for three T1 values:
TS = torch.logspace(1.3, 3.7, 40)  # 20 ms to 5 s
T1 = torch.tensor([830.0, 1330.0, 4000.0])

recovery = SaturationRecovery(TS=TS, flip=10.0)
signal = recovery(T1=T1)

closed_form = torch.sin(torch.deg2rad(torch.tensor(10.0))) * (
    1 - torch.exp(-TS / T1[:, None])
)
print(f"largest difference: {(signal.abs() - closed_form).abs().max():.1e}")

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.42 * PAGE_WIDTH))
for row, name in enumerate(TISSUES):
    ax.plot(TS, signal[row].abs(), "o", ms=4, color=SERIES[row], label=name)
    ax.plot(TS, closed_form[row], color=SERIES[row], lw=1)
ax.plot([], [], color=MUTED, lw=1, label="closed form")
ax.set(xscale="log", xlabel="TS (ms)", ylabel="|signal| (a.u.)", ylim=(0, None))
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The agreement with the analytical signal equation is within single-precision
# numerical accuracy for these inputs.
#
# Sequence description
# --------------------
#
# Use ``describe`` to inspect the events and timestamps generated by the
# layout. It returns a :class:`~blochsim.sequence.SequenceDescription`.
# Plot the description to check the event timing:
description = recovery.describe(TS=[50.0, 100.0, 200.0], flip=10.0)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(PAGE_WIDTH, 0.35 * PAGE_WIDTH))
description.plot(ax)
ax.set(ylim=(-8, 100))
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Three blocks, each with a saturation pulse, a wait of increasing length, a
# 10-degree excitation and a readout. Lesson 6 reads the same kind of object
# from a Pulseq file or a scanner.
#
# Derivatives
# -----------
#
# ``jacobian`` works on the new class without additional code. The derivative
# with respect to T1 is what a T1 fit requires:
signal, dT1 = recovery.jacobian("T1", T1=T1)

# %%
# Sequence parameters are PyTorch tensors, so derivatives with respect to them
# are obtained by reverse-mode autodiff (``backward``). Here, the gradient of
# the summed signal with respect to each saturation time:
TS_designed = TS.clone().requires_grad_(True)
total = recovery(TS=TS_designed, T1=830.0).abs().sum()
total.backward()

# sphinx_gallery_start_ignore
analytic = torch.sin(torch.deg2rad(torch.tensor(10.0))) * torch.exp(-TS / 830.0) / 830.0
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
ax.plot(TS, TS_designed.grad, "o", ms=4, color=SERIES[0], label="backward()")
ax.plot(TS, analytic, color=MUTED, lw=1, label="closed form")
ax.set(xscale="log", xlabel="TS (ms)", ylabel="∂signal / ∂TS (1/ms)")
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Sequence optimization uses derivatives like these to optimize acquisition
# parameters, as shown in the sequence optimization lessons.
#
# Additional physics
# ------------------
#
# The event-based framework also models transmit-field errors without changing
# the class. At B1 = 0.8, the saturation pulse rotates longitudinal
# magnetization by only 72 degrees, so saturation is incomplete:
low_b1 = recovery(T1=830.0, B1=0.8)
ideal = recovery(T1=830.0)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
ax.plot(TS, ideal.abs(), color=SERIES[0], label="B1 = 1")
ax.plot(TS, low_b1.abs(), color=SERIES[1], label="B1 = 0.8")
ax.set(xscale="log", xlabel="TS (ms)", ylabel="|signal| (a.u.)", ylim=(0, None))
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# At short saturation times, the residual longitudinal magnetization raises
# the signal relative to perfect saturation. At long times, the reduced
# 8-degree readout angle lowers the signal. Fitting the ideal saturation
# recovery model to this imperfect experiment can bias T1.
#
# Exercise
# --------
#
# Define an FSE signal model with T1, T2, M0 and B1 as properties,
# crushed refocusing and echo-centre sampling, 10 EPG orders and two repetitions. Schedule
# the refocusing pulses and echo samples from ESP, set the repetition
# duration from TR, and compare with FSEModel at B1 = 0.7.
#
# Define a saturation recovery model with T1, M0 and B1 as properties.
# Use a spoiled readout and one EPG order. For each saturation time,
# combine a 90-degree preparation, a spoiler, recovery, excitation and
# spoiled readout. Compare with the analytical signal equation and
# calculate the derivatives with respect to T1 and TS.
