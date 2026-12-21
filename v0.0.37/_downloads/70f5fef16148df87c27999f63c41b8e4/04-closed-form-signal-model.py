"""
============================
4. Closed-form signal model
============================

Some MR signals can be calculated directly from an analytical expression,
rather than by simulating individual sequence events. Such a signal model
can still be evaluated, differentiated and used for parameter estimation
or model-based reconstruction through the same interface. Here we implement
the spin-echo equation used by :class:`~blochsim.models.SpinEchoModel`.

**Learning objectives**

- Implement an analytical signal equation in ``evaluate``.
- Broadcast tissue maps and acquisition parameters with PyTorch.
- Compare the custom model with the built-in model.
- Calculate derivatives for parameter estimation.

Previous: :doc:`03-custom-signal-model`. Next: :doc:`05-advanced-physics`,
where we examine additional tissue properties and physical effects.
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
# Signal equation
# ---------------
#
# For an ideal 90–180-degree spin echo repeated every TR, the refocusing
# pulse also inverts longitudinal magnetization recovered during TE/2.
# The resulting steady-state signal is
#
# .. math::
#
#    S = M_0 \left(1 - 2 e^{-(T_R - T_E/2)/T_1} + e^{-T_R/T_1}\right)
#        e^{-T_E/T_2},
#
# where :math:`M_0` is the equilibrium magnetization. The bracket includes
# the effect of the 180-degree pulse on longitudinal magnetization recovered
# during the first half of TE. The library's simplified optional inversion
# contrast multiplies it by :math:`1 - (1 + \eta)\,e^{-T_I/T_1}`, with
# inversion efficiency :math:`\eta` and inversion time :math:`T_I`. This
# factorization is not a general solution for repeated inversion-prepared
# spin echoes with arbitrary recovery timing.
#
# ``evaluate``
# ------------
#
# A closed-form signal model implements ``evaluate`` instead of
# ``layout``. Call the model itself for simulation and use ``evaluate``
# to define the analytical expression. The hook receives tissue properties
# and protocol parameters. Declare the tissue names and their optional
# defaults in the class-level ``properties`` mapping.
#
# The framework supplies the parameters as tensors.
# Append an axis to the tissue tensors when the
# protocol contains vector-valued parameters, allowing tissue and echo-time
# dimensions to broadcast independently.
import torch

from blochsim import ClosedFormModel


class SpinEcho(ClosedFormModel):
    properties = {"T1": None, "T2": None, "M0": None, "inv_efficiency": None}

    def evaluate(self, properties, *, TE, TR, TI=None):
        timings = (TE, TR) if TI is None else (TE, TR, TI)
        held = (
            {name: value[..., None] for name, value in properties.items()}
            if any(t.ndim for t in timings)
            else properties
        )
        rate = 1e3 / held["T1"]  # 1/s
        echo_s, repetition_s = TE * 1e-3, TR * 1e-3
        recovered = (
            1
            - 2 * torch.exp(-rate * (repetition_s - echo_s / 2))
            + torch.exp(-rate * repetition_s)
        )
        if TI is not None:
            efficiency = held.get("inv_efficiency", 1.0)
            recovered = recovered * (
                1 - (1 + efficiency) * torch.exp(-rate * TI * 1e-3)
            )
        decay = torch.exp(-1e3 / held["T2"] * echo_s)
        return held.get("M0", 1.0) * recovered * decay


# %%
# Compare the custom implementation with the built-in model for two tissues
# and four echo times, with and without inversion preparation. Both use the
# same signal equation.
from blochsim.models import SpinEchoModel

TE = torch.tensor([10.0, 30.0, 60.0, 100.0])
T2 = torch.tensor([50.0, 100.0])
for extra in ({}, {"TI": 400.0}):
    ours = SpinEcho(TE=TE, TR=2000.0, **extra)(T1=1000.0, T2=T2)
    shipped = SpinEchoModel(TE=TE, TR=2000.0, **extra)(T1=1000.0, T2=T2)
    print(ours.shape, f"largest difference: {(ours - shipped).abs().max():.1e}")

# %%
# The output has one row per tissue and one column per echo time: the
# contrast axis appended to the tissue tensors.
#
# Derivatives
# -----------
#
# Since the expression uses differentiable PyTorch operations, use
# ``jacobian`` to obtain the T1 and T2 derivatives at TR = 2 s:
TE_dense = torch.linspace(5.0, 200.0, 80)
model = SpinEcho(TE=TE_dense, TR=2000.0)
signal = model(T1=1000.0, T2=80.0)
dT1, dT2 = model.jacobian("T1", "T2", T1=1000.0, T2=80.0)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
ax.plot(TE_dense, 1e3 * dT1, color=SERIES[0], label="∂S/∂T1 × 1000")
ax.plot(TE_dense, 1e3 * dT2, color=SERIES[1], label="∂S/∂T2 × 1000")
ax.axhline(0.0, color=MUTED, lw=0.5)
ax.set(xlabel="TE (ms)", ylabel="derivative (1/s)")
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# At fixed initial amplitude, monoexponential decay has greatest absolute
# T2 sensitivity at TE = T2. The finite-TR recovery term also depends on TE;
# joint fitting precision depends on the full Jacobian and the noise model.
# An analytical signal equation applies only under its assumptions. The
# formula here assumes ideal RF pulses and the specified spoiling and
# repetition history. Nonideal refocusing, as at B1 = 0.7 in lesson 3, can
# produce additional pathways that require an event-based model. The
# :doc:`derivatives explanation </explanations/derivatives>` covers how the
# Jacobian is used; the :doc:`signal models API </api/simulators>` lists
# the built-in analytical models.
#
# Exercise
# --------
#
# Implement a closed-form spin-echo signal model with partial longitudinal
# recovery and optional inversion preparation. Declare T1, T2, M0 and
# inv_efficiency as properties. Broadcast the two tensor dimensions to
# evaluate multiple echo times and tissues independently. Compare with SpinEchoModel
# with and without TI, then plot the T1 and T2 derivatives versus TE.
