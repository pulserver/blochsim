"""
==============================
1. Evaluating a signal model
==============================

BlochSim predicts MR signals from tissue properties and acquisition
parameters. In this lesson, we use the built-in fast spin echo (FSE) model
to compare echo trains across tissues, vary the refocusing angle and
calculate the signal derivative with respect to T2.

**Learning objectives**

- Evaluate a signal model for several tissues.
- Calculate signal derivatives with respect to tissue properties.
- Select an appropriate number of EPG orders and an execution device.

Next: :doc:`02-sequence-operators`, where we construct a spin echo from
individual sequence operators.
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
# Sequence
# --------
#
# The sequence is a CPMG echo train: a 90-degree excitation followed by 48
# refocusing pulses, echo spacing (ESP) 5 ms, repetition time 3 s.
#
# Initialize ``FSEModel`` with the echo spacing and repetition time. Built-in
# signal models take times in milliseconds and flip angles in degrees.
# Each element of the flip-angle array corresponds to one refocusing pulse.
import torch

from blochsim.models import FSEModel

fse = FSEModel(ESP=5.0, TR=3000.0)
flip = torch.full((48,), 180.0)

# %%
# Tissue
# ------
#
# Evaluate the model with T1 and T2 in milliseconds. Broadcasting the tissue
# parameters produces three signals from a single call. The T2 values are
# representative of white matter, grey matter and CSF. To isolate the effect
# of T2, we use the same T1 (1 s) for all three tissues.
T2 = torch.tensor([80.0, 110.0, 2000.0])

signal = fse(flip=flip, T1=1000.0, T2=T2)
print(signal.shape)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
for row, name in enumerate(TISSUES):
    ax.plot(range(1, 49), signal[row].abs(), color=SERIES[row], label=name)
ax.set(xlabel="echo", ylabel="|signal| (a.u.)", xlim=(1, 48), ylim=(0, None))
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The output has one row per tissue and one column per echo. With ideal
# 180-degree refocusing each train decays as exp(-TE/T2).
#
# Sequence parameters
# -------------------
#
# FSE protocols often reduce or vary refocusing angles to limit RF energy
# deposition. For a fixed RF waveform and duration, pulse energy scales with
# the square of the flip angle; scanner SAR also depends on the transmit field,
# pulse sequence and patient. At 60 degrees, stimulated echoes and other
# coherence pathways contribute to the signal. We retain more EPG orders for
# this simulation and verify convergence below.
signal60 = FSEModel(ESP=5.0, TR=3000.0, states=193)(
    flip=torch.full((48,), 60.0), T1=1000.0, T2=T2
)

# sphinx_gallery_start_ignore
fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 0.38 * PAGE_WIDTH), sharey=True)
for ax, values, title in (
    (axes[0], signal, "180° refocusing"),
    (axes[1], signal60, "60° refocusing"),
):
    for row, name in enumerate(TISSUES):
        ax.plot(range(1, 49), values[row].abs(), color=SERIES[row], label=name)
    ax.set(title=title, xlabel="echo", xlim=(1, 48), ylim=(0, None))
axes[0].set_ylabel("|signal| (a.u.)")
legend_outside(fig)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Refocusing pulses below 180 degrees transfer part of the transverse
# magnetization to longitudinal states. Later pulses can return this stored
# magnetization as stimulated echoes. The resulting mixture of pathways
# explains the oscillations and the slower late-echo decay in this example.
# The extended phase graph (EPG) tracks these pathways as configuration
# orders; see the :doc:`EPG explanation </explanations/epg>`.
#
# Tissue derivatives
# ------------------
#
# Model-based T2 fitting, as well as Cramér-Rao bound analysis, needs the
# derivative of the signal with respect to T2. ``jacobian()`` returns derivatives of the signal with respect to the named properties:
signal = fse(flip=flip, T1=1000.0, T2=T2)
dT2 = fse.jacobian("T2", flip=flip, T1=1000.0, T2=T2)

# %%
# The derivative is computed in forward mode alongside the signal, not by
# finite differences. As a check, compare it with a forward difference over a
# 1 ms step:
step = 1.0
finite = (fse(flip=flip, T1=1000.0, T2=T2 + step) - signal) / step

error = (dT2 - finite).abs().max() / dT2.abs().max()
print(f"largest difference: {error:.1e}")

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
for row, name in enumerate(TISSUES[:2]):
    ax.plot(range(1, 49), dT2[row].real, color=SERIES[row], label=name)
    ax.plot(range(1, 49), finite[row].real, "o", ms=3, mfc="none", color=SERIES[row])
ax.plot([], [], "o", ms=3, mfc="none", color=MUTED, label="finite difference")
ax.set(xlabel="echo", ylabel="∂signal / ∂T2 (1/ms)", xlim=(1, 48))
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The two derivatives agree within the accuracy of this finite difference.
# For a monoexponential signal at fixed initial amplitude, the magnitude of
# the T2 derivative peaks at TE = T2; optimal sampling for a joint fit also
# depends on the other unknowns and noise. Pass several property names to
# ``jacobian("T1", "T2", ...)`` to obtain a separate derivative for each.
#
# Accuracy and devices
# --------------------
#
# Two settings control accuracy and cost. Set the state budget at construction and the execution device at construction or evaluation.
#
# ``states`` is the number of retained EPG orders, including order zero. The
# number required depends on the gradient shifts, pulse angles and repetition
# history, not just the echo train length. With two unit shifts per refocusing
# pulse and two repetitions of 48 echoes, 193 orders give a conservative
# reference for this idealized schedule. Compare smaller state budgets against
# that reference: truncating higher orders can change later echoes when the
# pulses transfer their magnetization back to observable orders.
flip60 = torch.full((48,), 60.0)
reference = FSEModel(ESP=5.0, TR=3000.0, states=193)(flip=flip60, T1=1000.0, T2=T2)
for states in (10, 24, 48, 64, 96, 128):
    approximate = FSEModel(ESP=5.0, TR=3000.0, states=states)(
        flip=flip60, T1=1000.0, T2=T2
    )
    error = (approximate - reference).abs().max() / reference.abs().max()
    print(f"{states:3d} states: {error:.2%} relative error")

# %%
# Even 48 orders materially change this 60-degree train. With the tissue
# parameters above, 96 and 128 orders agree with the reference at the printed
# precision. Convergence is sequence- and tissue-dependent; the error need not
# decrease monotonically at each intermediate cutoff.
#
# The ``execution`` argument controls device selection. With the default
# (``"auto"``), small inputs are evaluated on their existing device. For large
# inputs, automatic GPU execution can distribute voxel batches across available
# GPUs, according to their memory capacity, and return the result to the input
# device. Select ``"cpu"`` or a specific device to override this behavior:
on_cpu = fse(flip=flip, T1=1000.0, T2=T2, execution="cpu")

# %%
# To use a particular GPU, select it with ``execution="cuda:0"`` or
# supply tensor inputs on that device. See the user guide for installation of
# the optional GPU kernels.

# %%
# Reuse the model when evaluating different tissues with the same protocol.
# When possible, BlochSim caches the sequence structure rather than rebuilding
# it for each evaluation.
#
# Evaluate the signal and use the model’s Jacobian method for its derivative:

fse = FSEModel(ESP=5.0, TR=3000.0)
signal = fse(flip=flip, T1=1000.0, T2=T2)
dT2 = fse.jacobian("T2", flip=flip, T1=1000.0, T2=T2)

# %%
# Exercise
# --------
#
# Simulate a 48-echo FSE train (ESP = 5 ms, TR = 3 s) for three tissues with
# T1 = 1 s and T2 = 80, 110 and 2000 ms. Compare 180- and 60-degree
# refocusing. Check the T2 derivative against a finite difference and verify
# convergence with respect to the number of EPG orders.
