"""
==================================
Joint relaxometry protocol design
==================================

This example selects flip angles for joint T1 and T2 estimation using a
DESPOT-style protocol comprising spoiled gradient echo and balanced SSFP
measurements [1]_. A Cramér-Rao bound derived from the joint signal Jacobian
provides a local precision objective. The optimized protocol is then tested
in a synthetic BrainWeb mapping experiment.

**Learning objectives**

- Compute a Cramér-Rao bound with `crlb` from a simulator's Jacobian.
- Minimize it over the flip angles of a DESPOT protocol.
- Check the bound against the error of maps fitted on a BrainWeb slice.

Prerequisites: Course lesson :doc:`../01-framework/01-first-simulation`.
"""

# %%
# .. colab-link::
#    :needs_gpu: 0
#
#    !pip install blochsim bartorch matplotlib brainweb-dl cmap
#    !wget --quiet --no-clobber https://raw.githubusercontent.com/pulserver/blochsim/main/docs/figure_style.py

# sphinx_gallery_start_ignore
import csv
import time
import warnings
from pathlib import Path

import brainweb_dl
import matplotlib.pyplot as plt
import numpy as np
from brainweb_dl import get_mri
from cmap import Colormap

from figure_style import MUTED, PAGE_WIDTH, SERIES, legend_outside

warnings.filterwarnings("ignore")

# One perceptually uniform colormap per relaxation parameter (Fuderer et al.,
# Magn. Reson. Med. 2025), so that a T1 map is never read as a T2 map. Both
# windows stop short of CSF, so white and grey matter take up most of the scale.
LIPARI = Colormap("crameri:lipari").to_matplotlib()
NAVIA = Colormap("crameri:navia").to_matplotlib()
MAPS = {
    "T1": (LIPARI, (0.0, 1200.0), "T1 (ms)"),
    "T2": (NAVIA, (0.0, 120.0), "T2 (ms)"),
    "M0": ("gray", (0.0, 1.0), "M0"),
}
BAR_WIDTH = 0.8  # inches taken by one colorbar
PANEL = (PAGE_WIDTH - 3 * BAR_WIDTH) / 3  # one image panel, inches


def panel(axis, values, cmap, limits, title=None):
    handle = axis.imshow(
        values, cmap=cmap, vmin=limits[0], vmax=limits[1], origin="upper"
    )
    axis.set(xticks=[], yticks=[], title=title)
    return handle


def scalebar(handle, axes, label):
    axes = list(np.ravel(axes))
    axes[0].figure.colorbar(handle, ax=axes, label=label, shrink=0.92, aspect=20)


def canvas(rows, columns, shape, *, bars=1, extra=0.6):
    """A grid of image panels in the proportion of the images."""
    return plt.subplots(
        rows,
        columns,
        squeeze=False,
        figsize=(
            columns * PANEL + bars * BAR_WIDTH,
            PANEL * shape[0] / shape[1] * rows + extra,
        ),
    )


# sphinx_gallery_end_ignore

# %%
# Sequences
# ---------
#
# The analytical SPGR and bSSFP simulators use fixed representative white- and
# grey-matter properties. The design variables are the scan flip angles. Define
# the Gaussian noise standard deviation relative to the fully relaxed
# magnetization.
import torch

import blochsim
from blochsim.optim import Bounded, SequenceDesign
from blochsim.simulators import SPGRSimulator, bSSFPSimulator

T1_MS = torch.tensor([830.0, 1330.0])
T2_MS = torch.tensor([80.0, 110.0])
NOISE = 0.005

spgr = SPGRSimulator(TE=2.0, TR=6.0, T1=T1_MS, T2star=T2_MS, M0=1.0, B0=0.0)
ssfp = bSSFPSimulator(TE=2.5, TR=5.0, T1=T1_MS, T2=T2_MS, M0=1.0, B0=0.0)

# %%
# Cost
# ----
#
# Estimate T1, T2, M0 and off-resonance B0 jointly. M0 and B0 are nuisance
# parameters, not assumed known. The SPGR expression depends on T2* (fixed here),
# not T2. Insert zero Jacobian rows for parameters absent from each model and
# concatenate the measurements. The Fisher information of independent
# measurements adds; :func:`~blochsim.optim.crlb` inverts it to give variance
# bounds.
JOINT = ("T1", "T2", "M0", "B0")


def rows(simulator, **design):
    present = [name for name in JOINT if name in simulator.exposes]
    _, jacobian = simulator.jacobian(present, **design)
    placed = jacobian.new_zeros(jacobian.shape[:-2] + (len(JOINT), jacobian.shape[-1]))
    where = torch.tensor([JOINT.index(name) for name in present])
    return placed.index_copy(-2, where, jacobian)


def bounds(spgr_flip, ssfp_flip):
    together = torch.cat(
        (rows(spgr, flip=spgr_flip), rows(ssfp, flip=ssfp_flip)), dim=-1
    )
    return blochsim.optim.crlb(together, noise_variance=NOISE**2)


# %%
# Normalize the T1 and T2 variance bounds by the squared reference values
# before averaging. This yields a dimensionless relative-precision objective.
# Taking its logarithm is monotonic and does not change the minimizer for a
# constant noise variance.


def precision(spgr_flip, ssfp_flip):
    """Relative variance of T1 and T2, averaged over the design tissues."""
    bound = bounds(spgr_flip, ssfp_flip)
    relative = bound[..., 0] / T1_MS**2 + bound[..., 1] / T2_MS**2
    return relative.mean().log()


# %%
# Design
# ------
#
# Use four SPGR and four bSSFP acquisitions. The example constrains the design
# angles to illustrative ranges with :class:`~blochsim.optim.Bounded`, not to
# a calibrated RF-power or SAR limit.
spgr_start = torch.tensor([2.0, 4.0, 8.0, 16.0])
ssfp_start = torch.tensor([10.0, 20.0, 40.0, 60.0])

design = SequenceDesign(
    precision,
    spgr_flip=Bounded(spgr_start, 1.0, 40.0),
    ssfp_flip=Bounded(ssfp_start, 1.0, 70.0),
)

# sphinx_gallery_start_ignore
start = time.time()
# sphinx_gallery_end_ignore
result = design.minimize(iterations=120, learning_rate=0.3)
# sphinx_gallery_start_ignore
design_time = time.time() - start
# sphinx_gallery_end_ignore

spgr_designed = result.parameters["spgr_flip"]
ssfp_designed = result.parameters["ssfp_flip"]

# %%
# The bound gives the standard deviation of each estimate, in percent of the
# value itself:

# sphinx_gallery_start_ignore
for label, angles_pair in (
    ("start", (spgr_start, ssfp_start)),
    ("designed", (spgr_designed, ssfp_designed)),
):
    bound = bounds(*angles_pair)
    sigma_t1 = 100.0 * bound[..., 0].sqrt() / T1_MS
    sigma_t2 = 100.0 * bound[..., 1].sqrt() / T2_MS
    print(
        f"{label:18s} "
        f"sigma(T1)/T1 = {sigma_t1[0]:.1f}%, {sigma_t1[1]:.1f}%   "
        f"sigma(T2)/T2 = {sigma_t2[0]:.1f}%, {sigma_t2[1]:.1f}%"
    )
print(f"designed in {design_time:.1f} s")
# sphinx_gallery_end_ignore

# %%
# Flip angles
# -----------
#
# The protocol has eight scans, four spoiled and four balanced, which differ
# only in flip angle:

# sphinx_gallery_start_ignore
fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 0.38 * PAGE_WIDTH), sharey=True)
for axis, start_angles, designed, title in (
    (axes[0], spgr_start, spgr_designed, "SPGR block"),
    (axes[1], ssfp_start, ssfp_designed, "bSSFP block"),
):
    index = torch.arange(1, start_angles.numel() + 1)
    axis.bar(index - 0.19, start_angles, width=0.36, color=MUTED, label="start")
    axis.bar(
        index + 0.19, designed.detach(), width=0.36, color=SERIES[1], label="designed"
    )
    for position, angle in zip(index, designed.detach(), strict=False):
        axis.annotate(
            f"{float(angle):.0f}",
            (float(position) + 0.19, float(angle)),
            ha="center",
            va="bottom",
        )
    axis.set(xlabel="acquisition", title=title, xticks=index.tolist())
axes[0].set_ylabel("flip angle (deg)")
axes[0].margins(y=0.15)  # headroom for the annotation over the tallest bar
legend_outside(fig)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The optimized schedules concentrate measurements at a few flip angles.
# Repeated measurements at informative settings can improve precision under
# independent noise. The particular settings depend on the joint signal model,
# reference tissue values, nuisance parameters, and bounds. Maximum signal does
# not in general imply maximum information about the desired parameters.

# sphinx_gallery_start_ignore
sweep = torch.linspace(1.0, 70.0, 200)
fig, axes = plt.subplots(1, 3, figsize=(PAGE_WIDTH, 0.4 * PAGE_WIDTH))

for axis, simulator, start_angles, designed, title in (
    (axes[0], spgr, spgr_start, spgr_designed, "SPGR"),
    (axes[1], ssfp, ssfp_start, ssfp_designed, "bSSFP"),
):
    curve = simulator.simulate(flip=sweep).abs()
    axis.plot(sweep, curve[0], color=SERIES[0], label="T1/T2 = 830/80 ms")
    axis.plot(sweep, curve[1], color=SERIES[2], label="T1/T2 = 1330/110 ms")
    sampled = simulator.simulate(flip=start_angles).abs()
    axis.plot(start_angles, sampled[0], "o", color=MUTED, label="start")
    sampled = simulator.simulate(flip=designed).abs()
    axis.plot(designed, sampled[0], "*", ms=12, color=SERIES[1], label="designed")
    axis.set(xlabel="flip angle (deg)", ylabel="|signal| (a.u.)", title=title)

axes[2].plot(result.loss.cpu(), color=MUTED)
axes[2].set(xlabel="iteration", ylabel="log relative CRLB", title="convergence")
legend_outside(fig)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Phantom
# -------
#
# BrainWeb subject 0, slice 90 provides tissue membership fractions. We assign
# each voxel a single effective relaxation time by averaging the tabulated tissue
# values with these fractions, and compute its proton density in the same way
# (with the occupancy included). This produces a continuous synthetic parameter
# map, not a physical simulation of a mixture of signals from distinct tissues.
# The resulting maps are the reference for this experiment.

# sphinx_gallery_start_ignore
BRAIN_TISSUES = (1, 2, 3, 8)  # CSF, grey matter, white matter, glial matter
SLICE = 90

table = Path(brainweb_dl.__file__).parent / "data" / "brainweb1_tissues.csv"
tissues = list(csv.DictReader(table.open()))
tissue_T1 = np.array([float(row["T1 (ms)"]) for row in tissues])[list(BRAIN_TISSUES)]
tissue_T2 = np.array([float(row["T2 (ms)"]) for row in tissues])[list(BRAIN_TISSUES)]
tissue_PD = np.array([float(row["PD (ms)"]) for row in tissues])[list(BRAIN_TISSUES)]

fractions = get_mri(sub_id=0, contrast="fuzzy")[SLICE].astype(np.float32)
fractions = fractions[..., list(BRAIN_TISSUES)]
# BrainWeb's first in-plane axis runs posterior to anterior, and an image is
# drawn from its first row down.
fractions = np.flipud(fractions).copy()
occupancy = fractions.sum(-1)
mask = occupancy > 0.5
share = np.maximum(occupancy, 1e-6)

T1_true = np.where(mask, fractions @ tissue_T1 / share, 0.0).astype(np.float32)
T2_true = np.where(mask, fractions @ tissue_T2 / share, 0.0).astype(np.float32)
M0_true = np.where(mask, fractions @ tissue_PD, 0.0).astype(np.float32)

truth = {
    "T1": torch.as_tensor(T1_true[mask].copy()),
    "T2": torch.as_tensor(T2_true[mask].copy()),
    "M0": torch.as_tensor(M0_true[mask].copy()),
}
fig, axes = canvas(1, 3, mask.shape, bars=3, extra=1.1)
for axis, values, name in (
    (axes[0, 0], T1_true, "T1"),
    (axes[0, 1], T2_true, "T2"),
    (axes[0, 2], M0_true, "M0"),
):
    cmap, limits, label = MAPS[name]
    scalebar(panel(axis, values, cmap, limits), axis, label)
fig.suptitle("BrainWeb subject 0, slice 90")
plt.show()
# sphinx_gallery_end_ignore

# %%
# Joint fit
# ---------
#
# Define a joint model by concatenating the signals of both analytical models.
# Fit the same four parameters for each protocol with bartorch's voxelwise
# Levenberg-Marquardt solver, :func:`~bartorch.apps.mobafit`, using identical
# initialization.
from bartorch import apps, nlop

from blochsim import ModelOperator, Simulator


class JointRelaxometry(Simulator):
    """Both blocks at fixed flip angles, as one signal model."""

    properties = ("T1", "T2", "M0", "B0")

    def __init__(self, spgr_flip, ssfp_flip):
        self.spoiled = SPGRSimulator(TE=2.0, TR=6.0, flip=spgr_flip)
        self.balanced = bSSFPSimulator(TE=2.5, TR=5.0, flip=ssfp_flip)

    def evaluate(self, properties, **sequence):
        T1, T2 = properties["T1"], properties["T2"]
        M0 = properties.get("M0", 1.0)
        B0 = properties.get("B0", 0.0)
        return torch.cat(
            (
                self.spoiled.simulate(T1=T1, T2star=T2, M0=M0, B0=B0),
                self.balanced.simulate(T1=T1, T2=T2, M0=M0, B0=B0),
            ),
            dim=-1,
        )


# %%
# The noise is independent in the real and imaginary channels, each at the
# standard deviation the bound was computed with. Simulate the slice with the
# designed protocol, add the noise and fit every voxel:
UNKNOWN = {
    "T1": (200.0, 5000.0),
    "T2": (20.0, 600.0),
    "M0": (0.1, 2.0),
    "B0": (-50.0, 50.0),
}
generator = torch.Generator().manual_seed(7)

joint = JointRelaxometry(spgr_designed, ssfp_designed)

clean = joint.simulate(B0=0.0, **truth)
noise = torch.randn((2, *clean.shape), generator=generator, dtype=torch.float32)
measured = clean + NOISE * torch.complex(noise[0], noise[1])

START = {"T1": 1000.0, "T2": 100.0, "M0": 1.0, "B0": 0.0}


def fitted(block, images):
    """Fit the four unknowns of every voxel, images given voxel by contrast."""
    model = nlop.SignalModel(
        ModelOperator(block, *UNKNOWN, bounds=UNKNOWN, amplitude=False),
        (images.shape[0],),
    )
    return apps.mobafit(images.mT.contiguous(), model, **START)


maps = fitted(joint, measured)  # {"T1": ..., "T2": ..., "M0": ..., "B0": ...}


# sphinx_gallery_start_ignore
def mapped(spgr_flip, ssfp_flip):
    """Play both blocks over the slice, then fit every voxel."""
    block = JointRelaxometry(spgr_flip, ssfp_flip)
    exact = block.simulate(B0=0.0, **truth)
    draw = torch.randn((2, *exact.shape), generator=generator, dtype=torch.float32)
    seen = exact + NOISE * torch.complex(draw[0], draw[1])

    start = time.time()
    found = fitted(block, seen)
    return found, time.time() - start


before, before_seconds = mapped(spgr_start, ssfp_start)
after, after_seconds = mapped(spgr_designed, ssfp_designed)
print(f"{2 * int(mask.sum())} joint fits in {before_seconds + after_seconds:.1f} s")
# sphinx_gallery_end_ignore

# %%
# Predicted precision
# -------------------
#
# The design bound was computed for two tissues. Evaluated at the relaxation
# times of each voxel, it gives a map of the predicted precision, against which
# the measured error is compared:


def predicted_sigma(spgr_flip, ssfp_flip):
    """Relative standard deviation the bound allows, voxel by voxel."""
    at_voxel = tuple(
        sequence.bind(T1=truth["T1"], M0=1.0, B0=0.0, **{name: truth["T2"]})
        for sequence, name in (
            (SPGRSimulator(TE=2.0, TR=6.0), "T2star"),
            (bSSFPSimulator(TE=2.5, TR=5.0), "T2"),
        )
    )
    together = torch.cat(
        (rows(at_voxel[0], flip=spgr_flip), rows(at_voxel[1], flip=ssfp_flip)), dim=-1
    )
    bound = blochsim.optim.crlb(together, noise_variance=NOISE**2)
    return {
        "T1": bound[..., 0].sqrt() / truth["T1"],
        "T2": bound[..., 1].sqrt() / truth["T2"],
    }


# sphinx_gallery_start_ignore
expected = {
    "start": predicted_sigma(spgr_start, ssfp_start),
    "designed": predicted_sigma(spgr_designed, ssfp_designed),
}
# sphinx_gallery_end_ignore

# %%
# Compare the root-mean-square estimation errors with the root mean of the
# predicted variance bounds. The bound assumes locally unbiased estimates and
# the specified Gaussian model; a finite sample of a nonlinear, bounded fit can
# differ from it. This comparison checks the trend in precision for this
# simulation, not a guarantee of attaining the bound.

# sphinx_gallery_start_ignore
found = {"start": before, "designed": after}


def rms(values):
    return 100.0 * float(values.square().mean().sqrt())


print(f"\n{'':18}{'T1':>26}{'T2':>26}")
print(f"{'':18}{'measured':>13}{'bound':>13}{'measured':>13}{'bound':>13}")
for label, fitted in found.items():
    line = f"{label:18}"
    for name in ("T1", "T2"):
        error = (fitted[name] - truth[name]) / truth[name]
        line += f"{rms(error):12.1f}%{rms(expected[label][name]):12.1f}%"
    print(line)
# sphinx_gallery_end_ignore

# %%
# Maps
# ----
#
# Compare the estimated parameter maps and their absolute errors using shared
# windows for each parameter.


# sphinx_gallery_start_ignore
def painted(values):
    """A flat vector of brain voxels, back in the shape of the slice."""
    image = np.zeros(mask.shape, dtype=np.float32)
    image[mask] = values.numpy(force=True)
    return image


for name in ("T1", "T2"):
    reference = T1_true if name == "T1" else T2_true
    cmap, limits, label = MAPS[name]
    residuals = {
        method: np.abs(painted(fitted[name]) - reference)
        for method, fitted in found.items()
    }
    top = max(float(np.percentile(values[mask], 98)) for values in residuals.values())

    fig, axes = canvas(2, 1 + len(found), mask.shape)
    panel(axes[0, 0], reference, cmap, limits, title="truth")
    axes[1, 0].set_visible(False)
    for column, method in enumerate(found, start=1):
        estimate = panel(
            axes[0, column], painted(found[method][name]), cmap, limits, title=method
        )
        error = panel(axes[1, column], residuals[method], "inferno", (0.0, top or 1.0))
    scalebar(estimate, axes[0], label)
    scalebar(error, axes[1, 1:], f"|error|, {label}")
    plt.show()
# sphinx_gallery_end_ignore

# %%
# Specification
# -------------
#
# A reproducible specification of this example:
#
# .. code-block:: text
#
#    With blochsim, design the flip angles of a joint DESPOT protocol: four
#    SPGR scans (TE 2 ms, TR 6 ms, up to 40 degrees) and four bSSFP scans (TE
#    2.5 ms, TR 5 ms, up to 70 degrees), for white and grey matter at 3 T.
#    Estimate T1, T2, M0 and B0 jointly. Minimize the log of the summed
#    relative Cramer-Rao bounds of T1 and T2 with SequenceDesign. Play the
#    start and designed protocols on BrainWeb slice 90 with noise of 0.5 %,
#    fit every voxel with bartorch's apps.mobafit, and compare the RMS error of
#    the T1 and T2 maps with the bound.
#
# References
# ----------
#
# .. [1] Teixeira, R. P. A. G., Malik, S. J., Hajnal, J. V., "Joint system
#    relaxometry (JSR) and Cramer-Rao lower bound optimization of sequence
#    parameters: a framework for enhanced precision of DESPOT T1 and T2
#    estimation", Magnetic Resonance in Medicine 79.1 (2018), pp. 234-245.
#    https://doi.org/10.1002/mrm.26670
