"""
============================
4. Closed-form signal model
============================

Many sequences have a signal equation: a spoiled gradient echo in steady
state, a spin echo with partial recovery, an inversion recovery. For those a
simulator returns the formula instead of playing events, and keeps everything
else a simulator offers: batched tissue inputs, derivatives, estimators and
model-based reconstruction. In this lesson you write the spin echo of
:class:`~blochsim.simulators.SpinEchoSimulator` this way.

**Learning objectives**

- Write ``evaluate`` for a closed-form signal.
- Read the protocol with ``played`` and ``tensors``.
- Lay tissue and contrasts on separate axes with ``with_contrast_axis``.
- Check the class against the shipped simulator and differentiate it.

Previous: :doc:`03-custom-signal-model`. Next: :doc:`05-advanced-physics`,
where the tissue gains more properties than T1 and T2.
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
# A 90-180 spin echo repeated every TR refocuses at TE/2 the magnetization
# recovered since the excitation, so the next excitation finds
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
# A closed-form simulator has no layout. It overrides ``evaluate``, which
# receives the tissue properties as a mapping, keyed by the names declared in
# ``properties`` (a closed form maps each name to ``None``: no kernel field
# reads it), and the sequence parameters of the call as keywords. Three
# helpers prepare them:
#
# - ``played`` merges the constructor's protocol with the call's.
# - ``tensors`` turns every number into a torch tensor, so the arithmetic is
#   torch's and differentiable.
# - ``with_contrast_axis`` gives the tissue a trailing axis when a sequence
#   parameter has several values, so voxels and echo times broadcast against
#   each other.
import torch

from blochsim import Simulator


class SpinEcho(Simulator):
    properties = {"T1": None, "T2": None, "M0": None, "inv_efficiency": None}

    def evaluate(self, properties, **sequence):
        return self._signal(properties, **self.tensors(**self.played(**sequence)))

    def _signal(self, properties, *, TE, TR, TI=None):
        timings = (TE, TR) if TI is None else (TE, TR, TI)
        held = self.with_contrast_axis(properties, *timings)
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
# Use defaults for properties that the caller omits. Compare our
# implementation with the shipped simulator over two tissues and four echo
# times, with and without inversion. These checks test agreement with the
# same assumed signal equation.
from blochsim.simulators import SpinEchoSimulator

TE = torch.tensor([10.0, 30.0, 60.0, 100.0])
T2 = torch.tensor([50.0, 100.0])
for extra in ({}, {"TI": 400.0}):
    ours = SpinEcho(TE=TE, TR=2000.0, **extra).simulate(T1=1000.0, T2=T2)
    shipped = SpinEchoSimulator(TE=TE, TR=2000.0, **extra).simulate(T1=1000.0, T2=T2)
    print(ours.shape, f"largest difference: {(ours - shipped).abs().max():.1e}")

# %%
# The output has one row per tissue and one column per echo time: the
# contrast axis ``with_contrast_axis`` added.
#
# Derivatives
# -----------
#
# The formula is written in torch, so ``jacobian`` differentiates it with no
# further code, here with respect to T1 and T2 at TR = 2 s:
TE_dense = torch.linspace(5.0, 200.0, 80)
model = SpinEcho(TE=TE_dense, TR=2000.0)
signal, (dT1, dT2) = model.jacobian(("T1", "T2"), T1=1000.0, T2=80.0)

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
# Jacobian is used; the :doc:`simulators API </api/simulators>` lists the
# shipped closed forms.
#
# Specification
# -------------
#
# .. code-block:: text
#
#    Write a closed-form blochsim Simulator for a spin echo with partial
#    longitudinal recovery and an optional inversion: properties T1, T2, M0
#    and inv_efficiency mapped to None; evaluate() reads the protocol with
#    played() and tensors(), puts the echo times on a contrast axis with
#    with_contrast_axis(), and returns the signal equation. Check it against
#    SpinEchoSimulator with and without TI, then plot its T1 and T2
#    derivatives against TE.
