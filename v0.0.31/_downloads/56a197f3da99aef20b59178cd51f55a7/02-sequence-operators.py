"""
=====================
2. Sequence operators
=====================

Lesson 1 used a shipped simulator. Every shipped simulator is written from
the same small set of building blocks, the *operators* of
:doc:`blochsim.sequence </api/sequence>`. In this lesson you build a spin echo from them,
lay it out in time, and simulate it.

**Learning objectives**

- Create the RF, wait, gradient and ADC operators, in SI units.
- Place operators in time, by duration or at an offset, and package them as one
  operator with ``@`` and :func:`~blochsim.sequence.combine_operators`.
- Know what each shipped readout plays, and the four presets that group them.
- Simulate a sequence of operators through a minimal
  :class:`~blochsim.Simulator`.

Previous: :doc:`01-first-simulation`. Next: :doc:`03-custom-signal-model`,
where the minimal simulator becomes one in the shipped form.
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
# Operators
# ---------
#
# A sequence operator (:class:`~blochsim.sequence.SequenceModule`) contains
# events and a duration. The low-level operators use seconds and radians;
# simulator layouts convert the public timings and angles from milliseconds
# and degrees. RF operators describe instantaneous rotations unless supplied
# with a sampled RF definition (lesson 5):
#
# - :func:`~blochsim.sequence.Excitation` and
#   :func:`~blochsim.sequence.Refocusing`: a pulse of a flip angle about a
#   phase. A refocusing pulse sits between two crusher gradients unless
#   ``crushed=False``.
# - :func:`~blochsim.sequence.Inversion`: an inversion, scaled by the tissue's
#   ``inv_efficiency``.
# - :func:`~blochsim.sequence.Delay`: free precession and relaxation for a
#   duration.
# - :func:`~blochsim.sequence.DephasingGradient` and
#   :func:`~blochsim.sequence.Spoil`: an unbalanced gradient, which moves every
#   configuration order by one, and ideal spoiling, which discards the
#   transverse magnetization. Neither takes time.
# - :func:`~blochsim.sequence.AdcSample`: one sample of the transverse
#   magnetization, demodulated by a phase.
#
# :func:`~blochsim.sequence.arrange_operators` lays operators out and returns
# their events and the end time. A bare operator starts where the previous one
# ended; an ``(offset_s, operator)`` pair starts at that offset. A spin echo at
# TE = 40 ms is a 90-degree excitation at 0, a refocusing pulse at TE/2 and a
# sample at TE:
import math

from blochsim.sequence import AdcSample, Excitation, Refocusing, arrange_operators

TE_S = 40e-3
spin_echo = [
    (0.0, Excitation(math.pi / 2, math.pi / 2)),
    (TE_S / 2, Refocusing(math.pi)),
    (TE_S, AdcSample()),
]
events, end_s = arrange_operators(*spin_echo)
for event in events:
    print(
        f"{event.type.name:4s} {event.timestamp_us / 1e3:5.1f} ms  {event.action.name}"
    )

# %%
# The refocusing pulse carries its crushers as an action, ``CRUSH_BEFORE |
# CRUSH_AFTER``: gradients are not separate events but attached to the event
# they surround.
#
# Composition
# -----------
#
# Two operators played back to back are one operator: ``a @ b`` adds their
# durations. :func:`~blochsim.sequence.combine_operators` packages parts with
# offsets into one operator of a stated duration. The shipped readouts are
# built this way; :func:`~blochsim.sequence.SPGRSample`, for example, is a
# sample, ideal spoiling and the rest of the repetition:
from blochsim.sequence import Delay, Spoil, SPGRSample, combine_operators


def spgr_sample(phase_rad=0.0, *, duration_s=0.0):
    """A sample, ideal spoiling, then the rest of the repetition."""
    return combine_operators(
        AdcSample(phase_rad), Spoil(), Delay(duration_s), duration_s=duration_s
    )


ours = arrange_operators(spgr_sample(duration_s=5e-3))
shipped = arrange_operators(SPGRSample(duration_s=5e-3))
print(ours == shipped)

# %%
# Readouts and presets
# --------------------
#
# These readout operators encode the sequence's dephasing assumptions. In
# particular, the position of the sample relative to the gradient shift
# distinguishes the two unbalanced steady-state signals:
#
# ======================================  ======================================
# Readout                                 Dephasing and sample ordering
# ======================================  ======================================
# :func:`~blochsim.sequence.SPGRSample`   ideal spoiling (spoiled gradient echo)
# :func:`~blochsim.sequence.FISPSample`   one unbalanced gradient (FID of an SSFP train)
# :func:`~blochsim.sequence.PSIFSample`   sampled after the unbalanced gradient (echo of an SSFP train)
# :func:`~blochsim.sequence.bSSFPSample`  nothing: the repetition is balanced
# :func:`~blochsim.sequence.FSESample`    nothing: the refocusing pulses carry the crushers
# ======================================  ======================================
#
# A preset assigns one operator to each kind of event: ``excitation``,
# ``refocusing``, ``inversion``, ``saturation``, ``preparation``, ``other``, ``readout`` and ``delay``. The
# four shipped presets differ in the readout, and the balanced one also leaves
# refocusing pulses uncrushed:
from blochsim.sequence import (
    BALANCED_OPERATORS,
    REFOCUSED_OPERATORS,
    SPOILED_OPERATORS,
    UNBALANCED_OPERATORS,
)

for name, preset in (
    ("SPOILED_OPERATORS", SPOILED_OPERATORS),
    ("UNBALANCED_OPERATORS", UNBALANCED_OPERATORS),
    ("BALANCED_OPERATORS", BALANCED_OPERATORS),
    ("REFOCUSED_OPERATORS", REFOCUSED_OPERATORS),
):
    print(f"{name:21s} readout = {preset.readout.__name__}")

# %%
# A preset specifies how the simulator handles imported RF and ADC events,
# including dephasing that is not represented by explicit gradient moments.
# Select the preset appropriate to the acquired sequence (lesson 6); choosing
# different handlers generally changes the predicted signal.
#
# Simulation
# ----------
#
# To simulate operators, a :class:`~blochsim.Simulator` subclass returns them
# from ``layout``. Its keyword arguments are the sequence parameters, here TE
# in milliseconds:
import torch

from blochsim import Simulator


class SpinEcho(Simulator):
    def layout(self, *, TE):
        echo_s = TE * 1e-3
        return [
            (0.0, Excitation(math.pi / 2, math.pi / 2)),
            (echo_s / 2, Refocusing(math.pi)),
            (echo_s, AdcSample()),
        ]


T2 = 80.0
echo_times = [10.0, 20.0, 40.0, 80.0, 160.0]
signal = torch.cat([SpinEcho(TE=te).simulate(T1=1000.0, T2=T2) for te in echo_times])
print(signal.abs())

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
dense = torch.linspace(0.0, 170.0, 200)
ax.plot(dense, torch.exp(-dense / T2), color=MUTED, lw=1, label="exp(-TE/T2)")
ax.plot(echo_times, signal.abs(), "o", color=SERIES[0], label="SpinEcho")
ax.set(xlabel="TE (ms)", ylabel="|signal| (a.u.)", ylim=(0, None))
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Each echo is exp(-TE/T2), the spin echo's closed form. At B1 = 0.7 the
# pulses fall short, 63 and 126 degrees, and the echo is
# sin(63°) sin²(63°) exp(-TE/T2): the excitation leaves part of the
# magnetization along z, and the refocusing pulse brings back only part of the
# rest.
low_b1 = SpinEcho(TE=40.0).simulate(T1=1000.0, T2=T2, B1=0.7).abs()
alpha = math.radians(0.7 * 90.0)
print(low_b1, math.sin(alpha) * math.sin(alpha) ** 2 * math.exp(-40.0 / T2))

# %%
# This class specifies the spin echo explicitly in its layout and uses the
# default simulation settings. It evaluates a single train from equilibrium;
# it does not define a repeated acquisition or a custom preset for interpreting
# imported events. Lesson 3 develops a reusable simulator with explicit tissue
# parameters, handlers and repetition time. The
# :doc:`signal model </explanations/signal-model>` and
# :doc:`EPG </explanations/epg>` explanations describe the underlying physics;
# see the :doc:`sequence API </api/sequence>` for all operators.
#
# Specification
# -------------
#
# .. code-block:: text
#
#    With blochsim operators, build a spin echo: a 90-degree excitation at 0,
#    a crushed 180-degree refocusing pulse at TE/2 and a sample at TE. Print
#    its events, check that a hand-built spoiled readout equals SPGRSample,
#    list the readout of each preset, and simulate the spin echo at five echo
#    times against exp(-TE/T2).
