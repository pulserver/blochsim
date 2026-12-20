"""
=====================
2. Physical operators
=====================

Lesson 1 introduced a built-in signal model. Here we construct a spin echo
using the sequence operators in :doc:`blochsim.sequence </api/sequence>`,
then evaluate it as a signal model.

**Learning objectives**

- Create RF pulses, waits, gradient shifts and ADC samples in SI units.
- Schedule events using durations or explicit time offsets.
- Combine operators with ``@`` and :class:`~blochsim.operators.SequenceOperator`.
- Select event handlers for different readout and dephasing assumptions.
- Evaluate a sequence of operators using :class:`~blochsim.SignalModel`.

Previous: :doc:`01-first-simulation`. Next: :doc:`03-custom-signal-model`,
where we define reusable FSE and saturation recovery models.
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
# Each physical operator is an instance of :class:`~blochsim.operators.Operator`
# and has a duration. Operators use seconds and radians;
# built-in signal models convert their public parameters from milliseconds
# and degrees. RF pulses are instantaneous unless a sampled RF waveform is
# supplied (Lesson 5):
#
# - :class:`~blochsim.operators.Excitation` and
#   :class:`~blochsim.operators.CrushedRefocusing`: a pulse of a flip angle about a
#   phase. ``CrushedRefocusing`` includes one EPG shift on either side of the pulse;
#   ``Refocusing`` does not.
# - :class:`~blochsim.operators.IdealInversion`: an inversion, scaled by the tissue's
#   ``inv_efficiency``.
# - :class:`~blochsim.operators.Wait`: free precession and relaxation for a
#   duration.
# - :class:`~blochsim.operators.ShiftOrder` and
#   :class:`~blochsim.operators.SpoilTransverse`: an unbalanced gradient, which moves every
#   configuration order by one, and ideal spoiling, which discards the
#   transverse magnetization. Neither takes time.
# - :class:`~blochsim.operators.Sample`: one sample of the transverse
#   magnetization, demodulated by a phase.
#
# :meth:`~blochsim.sequence.SequenceDescription.from_operators` produces a
# description of the timed operations for inspection. An operator without an
# explicit offset begins at the end of the preceding operator. To place an
# operator at a prescribed time, use an ``(offset_s, operator)`` pair.
# For a spin echo at TE = 40 ms, place the 90-degree excitation at time zero,
# the refocusing pulse at TE/2 and the signal sample at TE:
import math

from blochsim.operators import Sample, Excitation, CrushedRefocusing
from blochsim.sequence import SequenceDescription

TE_S = 40e-3
spin_echo = [
    (0.0, Excitation(math.pi / 2, math.pi / 2)),
    (TE_S / 2, CrushedRefocusing(math.pi)),
    (TE_S, Sample()),
]
description = SequenceDescription.from_operators(*spin_echo)
for event in description.events:
    print(
        f"{event.type.name:4s} {event.timestamp_us / 1e3:5.1f} ms  {event.action.name}"
    )

# %%
# The flags ``CRUSH_BEFORE | CRUSH_AFTER`` associate EPG gradient shifts
# with the refocusing pulse. They do not represent separately timed gradient
# waveforms.
#
# Composition
# -----------
#
# The expression ``a @ b`` combines two consecutive operators.
# :class:`~blochsim.operators.SequenceOperator` combines several operators
# with optional time offsets into one module. For example,
# :class:`~blochsim.operators.SampleThenSpoil` combines signal sampling, ideal spoiling
# and recovery until the end of the repetition:
from blochsim.operators import Wait, SpoilTransverse, SampleThenSpoil, SequenceOperator


class SpoiledReadout(SequenceOperator):
    """Sample, spoil, and wait."""

    def __init__(self, phase_rad=0.0, *, duration_s=0.0):
        super().__init__(
            Sample(phase_rad),
            SpoilTransverse(),
            Wait(duration_s),
            duration_s=duration_s,
        )


ours = SequenceDescription.from_operators(SpoiledReadout(duration_s=5e-3)).events
shipped = SequenceDescription.from_operators(SampleThenSpoil(duration_s=5e-3)).events
print(ours == shipped)

# %%
# Readouts and event handlers
# ---------------------------
#
# These readout operators encode the sequence's dephasing assumptions. In
# particular, the position of the sample relative to the gradient shift
# distinguishes the two unbalanced steady-state signals:
#
# ======================================  ======================================
# Readout                                 Dephasing and sample ordering
# ======================================  ======================================
# :class:`~blochsim.operators.SampleThenSpoil`   ideal spoiling (spoiled gradient echo)
# :class:`~blochsim.operators.SampleThenShift`   one unbalanced gradient (FID of an SSFP train)
# :class:`~blochsim.operators.ShiftThenSample`   sampled after the unbalanced gradient (echo of an SSFP train)
# :class:`~blochsim.operators.SampleThenWait`  no net gradient shift (balanced)
# :class:`~blochsim.operators.SampleEchoCenter`    no readout shift; crushers are associated with refocusing
# ======================================  ======================================
#
# An event handler associates an RF or ADC role with an operator class.
# Specify the operations required for the acquisition explicitly:
from blochsim.sequence import EventHandlers
from blochsim.operators import SampleEchoCenter, SampleThenSpoil

handlers = EventHandlers(
    excitation=Excitation,
    refocusing=CrushedRefocusing,
    readout=SampleEchoCenter,
)
print(handlers.readout.__name__)

# %%
# The same handler mapping can be used in a synthetic layout and when
# interpreting reduced RF and ADC descriptions from Pulseq or MRD. The
# operators specify idealized EPG actions rather than gradient waveforms.
#
# Simulation
# ----------
#
# To simulate operators, a :class:`~blochsim.SignalModel` subclass returns them
# from ``layout``. Its keyword arguments are the sequence parameters, here TE
# in milliseconds:
import torch

from blochsim import SignalModel


class SpinEcho(SignalModel):
    def layout(self, *, TE):
        echo_s = TE * 1e-3
        return [
            (0.0, Excitation(math.pi / 2, math.pi / 2)),
            (echo_s / 2, CrushedRefocusing(math.pi)),
            (echo_s, Sample()),
        ]


T2 = 80.0
echo_times = [10.0, 20.0, 40.0, 80.0, 160.0]
signal = torch.cat([SpinEcho(TE=te)(T1=1000.0, T2=T2) for te in echo_times])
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
# With ideal pulses, the spin-echo amplitude is exp(-TE/T2). At B1 = 0.7,
# nominal excitation and refocusing angles of 90 and 180 degrees become
# 63 and 126 degrees. The spin-echo amplitude is then
# sin(63°) sin²(63°) exp(-TE/T2) for the modeled single echo.
low_b1 = SpinEcho(TE=40.0)(T1=1000.0, T2=T2, B1=0.7).abs()
alpha = math.radians(0.7 * 90.0)
print(low_b1, math.sin(alpha) * math.sin(alpha) ** 2 * math.exp(-40.0 / T2))

# %%
# This model describes one echo starting from equilibrium. It does not include
# a repetition duration or define new handlers for imported events. Lesson 3
# introduces these features. For the physical assumptions, see the
# :doc:`signal model </explanations/signal-model>` and
# :doc:`EPG </explanations/epg>` explanations; the
# :doc:`sequence API </api/sequence>` lists the available operators.
#
# Exercise
# --------
#
# Construct a spin echo with a 90-degree excitation, a crushed 180-degree
# refocusing pulse at TE/2 and a sample at TE. Inspect the event times and
# compare the signal at five echo times with exp(-TE/T2). Compose a spoiled
# readout and compare it with ``SampleThenSpoil``. Inspect the handler mapping.
