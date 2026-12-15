"""
=======================
3. Custom signal model
=======================

Lesson 2 simulated a spin echo from operators through a minimal
:class:`~blochsim.Simulator`. A shipped simulator is the same kind of class,
with a few class attributes that state its tissue, its sequence family and
how it repeats. In this lesson you write two in that form: the fast spin echo
of lesson 1, checked against :class:`~blochsim.simulators.FSESimulator`, and
a saturation recovery, checked against its closed form.

**Learning objectives**

- Declare the tissue properties, the operator preset, the configuration states
  and the playings of a simulator as class attributes.
- Write a layout of timed events from the sequence parameters, in ms and
  degrees, converted to SI units.
- Set the repetition time with ``repetition_s``, and hold a property fixed.
- Inspect the generated description, and differentiate with respect to tissue
  and sequence parameters.

Previous: :doc:`02-sequence-operators`. Next: :doc:`04-closed-form-signal-model`,
where the signal comes from a formula instead of a layout.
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
# Class attributes
# ----------------
#
# A simulator states its physics as class attributes:
#
# - ``properties``: the tissue properties a call takes, each mapped to its
#   field of :class:`~blochsim.sequence.TissueProperties` (``"T1": "t1_ms"``).
#   Properties of lesson 5 that are not listed, such as ``B0``, are still
#   accepted.
# - ``fixed``: fields held at one value, for a property the sequence is not
#   sensitive to.
# - ``operators``: the preset of lesson 2 that plays each kind of event.
# - ``states``: the configuration states kept; ``None`` sizes them from the
#   sequence.
# - ``repetitions``: how many times the layout is played before the signal is
#   recorded from the last playing.
#
# The sequence parameters are the keyword arguments of ``layout``, in the units
# a user writes (ms, degrees); the layout converts them to the SI units of the
# operators.
#
# Fast spin echo
# --------------
#
# A fast spin echo (FSE) is a 90-degree excitation, then one refocusing pulse
# per echo, spaced ESP, with each echo midway between two pulses. Its readouts
# sample at the echo and play no gradient, and its refocusing pulses are
# crushed: the ``REFOCUSED_OPERATORS`` preset. The pulses are placed at the
# times they are timed from, ``(offset_s, operator)``, so the echoes fall at
# multiples of ESP whatever each operator's duration.
#
# A scanner repeats the train every TR. The first playing starts from
# equilibrium; the second starts from what the first left after the TR
# recovered it. ``repetitions = 2`` plays the train twice, and ``repetition_s``
# returns the TR in seconds, so the recovery is TR long rather than the span of
# the train. ``per_event`` turns a scalar phase into one per pulse:
import torch

from blochsim import Simulator
from blochsim.sequence import REFOCUSED_OPERATORS


class FastSpinEcho(Simulator):
    properties = {"T1": "t1_ms", "T2": "t2_ms", "M0": "m0", "B1": "b1"}
    operators = REFOCUSED_OPERATORS
    states = 10
    repetitions = 2

    def layout(self, *, flip, ESP, phases=0.0, exc_flip=90.0, exc_phase=90.0, TR=1e6):
        angles = torch.deg2rad(torch.atleast_1d(torch.as_tensor(flip)))
        turns = torch.deg2rad(self.per_event(phases, angles))
        spacing_s = ESP * 1e-3
        parts = [
            (
                0.0,
                self.operators.excitation(
                    torch.pi / 180.0 * exc_flip, torch.pi / 180.0 * exc_phase
                ),
            )
        ]
        for index in range(angles.shape[-1]):
            echo_s = (index + 1) * spacing_s
            parts.append(
                (
                    echo_s - 0.5 * spacing_s,
                    self.operators.refocusing(angles[index], turns[index]),
                )
            )
            parts.append((echo_s, self.operators.readout(turns[index])))
        return parts

    def repetition_s(self, played_s, **protocol):
        return protocol.get("TR", 1e6) * 1e-3


# %%
# This is the layout of :class:`~blochsim.simulators.FSESimulator`, which also
# stacks trains of several TRs. Compare the two at B1 = 0.7, where the
# refocusing pulses are 126 degrees:
from blochsim.simulators import FSESimulator

protocol = dict(flip=torch.full((8,), 180.0), ESP=10.0, TR=3000.0)
T2 = torch.tensor([80.0, 110.0, 2000.0])
ours = FastSpinEcho(**protocol).simulate(T1=830.0, T2=T2, B1=0.7)
shipped = FSESimulator(**protocol).simulate(T1=830.0, T2=T2, B1=0.7)
print(f"largest difference: {(ours - shipped).abs().max():.1e}")

# %%
# Played once (``repetitions=1``), the train starts from full magnetization
# instead of what a 3 s TR recovers to, and every echo is a few percent too
# bright. The shorter the TR against T1, the larger the error:
once = FastSpinEcho(**protocol, repetitions=1).simulate(T1=830.0, T2=T2, B1=0.7)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
echoes = range(1, 9)
ax.plot(echoes, shipped[0].abs(), color=MUTED, lw=1, label="FSESimulator")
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
# Each block of a saturation recovery is a 90-degree pulse followed by a
# spoiler, which nulls the magnetization; a saturation time TS of free
# recovery; and a low-flip-angle spoiled readout. Over a set of saturation
# times the signal is
#
# .. math::
#
#    S(T_S) = M_0 \sin\alpha \, \left(1 - e^{-T_S/T_1}\right),
#
# which serves as the reference for the simulation.
#
# The readout spoils, so the preset is ``SPOILED_OPERATORS``. The saturation
# pulse is played by the ``preparation`` handler, an excitation tagged as a
# preparation, then :func:`~blochsim.sequence.Spoil`. Every block starts and
# ends with spoiling, so no transverse coherence survives between events: one
# configuration state is exact, and T2 never reaches the signal, so it is held
# fixed rather than asked for:
from blochsim.sequence import SPOILED_OPERATORS, Delay, Spoil


class SaturationRecovery(Simulator):
    properties = {"T1": "t1_ms", "M0": "m0", "B1": "b1"}
    fixed = {"t2_ms": 100.0}
    operators = SPOILED_OPERATORS
    states = 1

    def layout(self, *, TS, flip):
        angle = torch.deg2rad(torch.as_tensor(flip))
        parts = []
        for wait_s in torch.as_tensor(TS) * 1e-3:
            parts += [self.operators.preparation(torch.pi / 2), Spoil(), Delay(wait_s)]
            parts += [self.operators.excitation(angle), self.operators.readout()]
        return parts


# %%
# The bare operators play back to back, each starting where the previous
# ended, so the saturation time is the delay between the spoiler and the
# readout pulse.
#
# Simulation
# ----------
#
# The class is used like a shipped simulator, here at three T1 values:
TS = torch.logspace(1.3, 3.7, 40)  # 20 ms to 5 s
T1 = torch.tensor([830.0, 1330.0, 4000.0])

recovery = SaturationRecovery(TS=TS, flip=10.0)
signal = recovery.simulate(T1=T1)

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
# The simulation matches the closed form to single precision. Since blochsim
# evaluates the events individually, the agreement validates the layout.
#
# Sequence description
# --------------------
#
# ``describe`` returns the events the layout produced, with their
# timestamps, as a :class:`~blochsim.sequence.SequenceDescription`; ``plot`` displays
# them. This is the first thing to inspect when a result is unexpected:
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
total = recovery.simulate(TS=TS_designed, T1=830.0).abs().sum()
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
# This gradient is the basis of sequence optimization; the sequence design
# Applications use it on complete protocols.
#
# Additional physics
# ------------------
#
# The physics of lesson 5 is controlled by tissue properties and therefore
# applies to any simulator, this one included, unchanged. With B1 = 0.8 the
# saturation pulse is 72 degrees, and saturation is incomplete:
low_b1 = recovery.simulate(T1=830.0, B1=0.8)
ideal = recovery.simulate(T1=830.0)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
ax.plot(TS, ideal.abs(), color=SERIES[0], label="B1 = 1")
ax.plot(TS, low_b1.abs(), color=SERIES[1], label="B1 = 0.8")
ax.set(xscale="log", xlabel="TS (ms)", ylabel="|signal| (a.u.)", ylim=(0, None))
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# At short saturation times the residual longitudinal magnetization raises
# the signal; at long ones the 8-degree readout lowers it. A T1 fit that
# ignores B1 is biased by both effects.
#
# Specification
# -------------
#
# What this lesson built, stated the way you would ask an agent for it:
#
# .. code-block:: text
#
#    Write two blochsim Simulators in the shipped form. A fast spin echo:
#    T1, T2, M0 and B1 as properties, REFOCUSED_OPERATORS, 10 states, two
#    playings, refocusing pulses at (n - 1/2) ESP and echoes at n ESP,
#    repetition time TR; check it against FSESimulator at B1 = 0.7. A
#    saturation recovery: T1, M0 and B1 as properties, T2 fixed,
#    SPOILED_OPERATORS, one state; per saturation time, a 90-degree
#    preparation, a spoiler, a wait TS, an excitation and a spoiled readout;
#    check it against M0 sin(flip) (1 - exp(-TS/T1)), then take its T1
#    derivative and its gradient with respect to TS.
