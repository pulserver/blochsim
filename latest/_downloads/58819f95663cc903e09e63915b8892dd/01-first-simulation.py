"""
================================
1. Simulating a shipped sequence
================================

blochsim computes the signal of an MR sequence for given tissue properties,
together with its derivatives with respect to those properties and to the
sequence parameters. This lesson uses the fast spin echo (FSE) simulator
shipped with blochsim: you simulate three tissues, change the refocusing
angle, and compute the derivative of the signal with respect to T2.

**Learning objectives**

- Construct a shipped simulator and evaluate it for several tissues.
- Take the derivative of the signal with respect to a tissue property.
- Choose how many configuration states to keep, and where the simulation runs.

Next: :doc:`02-sequence-operators`, where you build a sequence from the
operators every shipped simulator is written with.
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
# Create an FSE simulator from the echo spacing and repetition time. Simulator
# timings are in milliseconds and flip angles in degrees. The flip-angle array
# specifies one refocusing pulse per echo; its length sets the echo train length.
import torch

from blochsim.simulators import FSESimulator

fse = FSESimulator(ESP=5.0, TR=3000.0)
flip = torch.full((48,), 180.0)

# %%
# Tissue
# ------
#
# Pass tissue parameters when calling the simulator, in this case T1 and T2
# in milliseconds. The simulator broadcasts scalar and tensor-valued parameters
# and can evaluate the resulting tissue batch on CPU or GPU. The three T2
# values illustrate the progressively longer transverse relaxation of white
# matter, grey matter and CSF. We hold T1 fixed at 1 s to isolate the effect of
# T2, rather than model realistic T1 values for all three tissues.
T2 = torch.tensor([80.0, 110.0, 2000.0])

signal = fse.simulate(flip=flip, T1=1000.0, T2=T2)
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
signal60 = fse.simulate(flip=torch.full((48,), 60.0), T1=1000.0, T2=T2, states=193)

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
# derivative of the signal with respect to T2. ``jacobian`` returns the signal
# and its derivatives with respect to the named properties:
signal, dT2 = fse.jacobian("T2", flip=flip, T1=1000.0, T2=T2)

# %%
# The derivative is computed in forward mode alongside the signal, not by
# finite differences. As a check, compare it with a forward difference over a
# 1 ms step:
step = 1.0
finite = (fse.simulate(flip=flip, T1=1000.0, T2=T2 + step) - signal) / step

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
# ``jacobian(("T1", "T2"), ...)`` to obtain a separate derivative for each.
#
# Accuracy and devices
# --------------------
#
# Two settings control accuracy and cost. Both can be passed to the
# constructor or to the call.
#
# ``states`` is the number of retained EPG orders, including order zero. The
# number required depends on the gradient shifts, pulse angles and repetition
# history, not just the echo train length. With two unit shifts per refocusing
# pulse and two repetitions of 48 echoes, 193 orders give a conservative
# reference for this idealized schedule. Compare smaller state budgets against
# that reference: truncating higher orders can change later echoes when the
# pulses transfer their magnetization back to observable orders.
flip60 = torch.full((48,), 60.0)
reference = fse.simulate(flip=flip60, T1=1000.0, T2=T2, states=193)
for states in (10, 24, 48, 64, 96, 128):
    approximate = fse.simulate(flip=flip60, T1=1000.0, T2=T2, states=states)
    error = (approximate - reference).abs().max() / reference.abs().max()
    print(f"{states:3d} states: {error:.2%} relative error")

# %%
# Even 48 orders materially change this 60-degree train. With the tissue
# parameters above, 96 and 128 orders agree with the reference at the printed
# precision. Convergence is sequence- and tissue-dependent; the error need not
# decrease monotonically at each intermediate cutoff.
#
# ``execution=`` selects the device. By default (``"auto"``) a small problem
# runs where its tensors are, and a large one is cut into chunks of voxels
# spread over every GPU, each sized to the card's free memory; the signal comes
# back where the tensors are. ``"cpu"`` or a named device overrides this:
on_cpu = fse.simulate(flip=flip, T1=1000.0, T2=T2, execution="cpu")

# %%
# On a machine with a card, ``fse.to("cuda")`` moves the simulator, and tensors
# given on the same device are simulated there, with the signal returned on it.
# The GPU kernels are an optional install, covered in the user guide.

# %%
# The simulator caches the resolved sequence structure when the layout permits
# it. Reuse an instance when simulating the same protocol with different
# tissue parameters.
#
# :func:`blochsim.simulate` runs any simulator in one call, with or without
# its Jacobian:
from blochsim import simulate

signal, dT2 = simulate(
    FSESimulator(), flip=flip, ESP=5.0, TR=3000.0, T1=1000.0, T2=T2, diff="T2"
)

# %%
# Specification
# -------------
#
# .. code-block:: text
#
#    With blochsim, simulate a fast spin echo of 48 echoes, 5 ms apart, TR 3 s,
#    in white matter, grey matter and CSF (T1 1 s; T2 80, 110 and 2000 ms).
#    Compare 180 and 60 degree refocusing trains. Return the derivative of the
#    signal with respect to T2, checked against a finite difference, and check
#    that the number of configuration states kept is enough for the 60 degree
#    train.
