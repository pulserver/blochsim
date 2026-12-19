"""
=====================================
T2 mapping by nonlinear least squares
=====================================

This example estimates T2 from a synthetic multi-echo decay by nonlinear
least squares and dictionary matching. A constant additive offset represents
an imperfect baseline model. Although this is a useful simplified test of a
nuisance parameter, it is not the exact Rician or noncentral-chi distribution
of magnitude MRI noise. Ignoring the offset biases the decay fit; including
it increases the size of the dictionary or adds a parameter to the nonlinear
fit. BlochSim provides the model and its derivatives, while bartorch's
``apps.mobafit`` performs the voxelwise fit.

**Learning objectives**

- Supply a blochsim model and its Jacobian to a nonlinear least-squares fit.
- Add a noise-floor offset as an extra unknown.
- Compare the fit with dictionary matching on the same data.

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
from brainweb_dl import get_mri
from cmap import Colormap

from figure_style import MUTED, PAGE_WIDTH, SERIES, legend_outside

warnings.filterwarnings("ignore")

# One perceptually uniform colormap per relaxation parameter (Fuderer et al.,
# Magn. Reson. Med. 2025), so that a T1 map is not read as a T2 map. Both
# relaxation windows stop short of CSF: white and grey matter take up most of
# the scale and CSF saturates.
STYLE = {
    "T1": (Colormap("crameri:lipari").to_matplotlib(), (0.0, 1200.0), "T1 (ms)"),
    "T2": (Colormap("crameri:navia").to_matplotlib(), (0.0, 120.0), "T2 (ms)"),
    "M0": ("gray", (0.0, 1.0), "M0 (a.u.)"),
}
BAR_WIDTH = 0.8  # inches taken by one colorbar
PANEL = (PAGE_WIDTH - BAR_WIDTH) / 4  # side of one image panel, inches


def panel(axis, values, cmap, limits, title=None, ylabel=None):
    """One map without ticks; the handle is what a row shares a colorbar from."""
    handle = axis.imshow(
        values, cmap=cmap, vmin=limits[0], vmax=limits[1], origin="upper"
    )
    axis.set_xticks([])
    axis.set_yticks([])
    if title is not None:
        axis.set_title(title)
    if ylabel is not None:
        axis.set_ylabel(ylabel)
    return handle


def scalebar(handle, axes, label):
    """One colorbar for a group of panels."""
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


def painted(values):
    """A flat vector of brain voxels, back in the shape of the slice."""
    image = np.zeros(mask.shape, dtype=np.float32)
    image[mask] = values.numpy(force=True)
    return image


def footprint(problem):
    """MiB the fitted estimator holds."""
    held = sum(t.numel() * t.element_size() for t in problem.buffers())
    return held / 2**20


def mapped(problem, passes=3):
    """Map the slice a few times: the quickest pass, and the peak GPU memory."""
    on_device = torch.cuda.is_available()
    problem(measured[:64], execution="auto")
    if on_device:
        torch.cuda.reset_peak_memory_stats()
    best = float("inf")
    for _ in range(passes):
        start = time.perf_counter()
        maps = problem(measured, execution="auto")
        best = min(best, time.perf_counter() - start)
    peak = torch.cuda.max_memory_allocated() / 2**20 if on_device else float("nan")
    return maps, best, peak


def error(estimate, reference):
    """Median relative error, in percent."""
    return float(100 * ((estimate - reference).abs() / reference).median())


def held(megabytes):
    """Memory in MiB, or a dash on a machine without a GPU."""
    return f"{megabytes:6.0f} MiB" if np.isfinite(megabytes) else f"{'--':>10}"


# sphinx_gallery_end_ignore
import numpy as np
import torch

from bartorch import apps, nlop

from blochsim import ModelOperator
from blochsim.estimators import DictionaryMatcher
from blochsim.simulators import MultiEchoSimulator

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
# BrainWeb's first in-plane axis runs posterior to anterior; flipping puts
# anterior at the top of every figure.
fractions = np.flipud(fractions).copy()
occupancy = fractions.sum(-1)
mask = occupancy > 0.5

# A mixed voxel takes the average of its tissues' parameters, the value a fit
# can return: no single T1 describes a voxel that is half one tissue and half
# another.
share = np.maximum(occupancy, 1e-6)
T1_true = np.where(mask, fractions @ tissue_T1 / share, 0.0).astype(np.float32)
T2_true = np.where(mask, fractions @ tissue_T2 / share, 0.0).astype(np.float32)
M0_true = np.where(mask, fractions @ tissue_PD, 0.0).astype(np.float32)

MAPS = (
    ("T2", T2_true),
    ("M0", M0_true),
)
figure, axes = canvas(1, 2, mask.shape, bars=2, extra=1.1)
for axis, (name, values) in zip(axes[0], MAPS, strict=True):
    cmap, limits, label = STYLE[name]
    scalebar(panel(axis, values, cmap, limits), axis, label)
figure.suptitle("BrainWeb subject 0, slice 90")
plt.show()
# sphinx_gallery_end_ignore
truth = torch.as_tensor(T2_true[mask].copy())
density = torch.as_tensor(M0_true[mask].copy())

# %%
# Measurement and noise floor
# ---------------------------
#
# Simulate 16 echoes from 10 to 200 ms with a monoexponential signal
# :math:`M_0\exp(-TE/T_2)+c`. Here the constant baseline offset is 0.05 and the
# added real Gaussian noise has standard deviation 0.005. This is an illustrative
# additive-offset model, not an exact magnitude-noise likelihood.
ECHOES = 16
TE = torch.linspace(10.0, 200.0, ECHOES)
NOISE_STD = 0.005
FLOOR = 0.05

simulator = MultiEchoSimulator(TE=TE)

clean = simulator.simulate(T2=truth, M0=density, offset=FLOOR)
generator = torch.Generator().manual_seed(42)
measured = clean + NOISE_STD * torch.randn(clean.shape, generator=generator)

# %%
# Late echoes of the shorter-T2 tissues approach the offset. A long-T2 decay
# remains above it throughout this echo train, making T2 and the baseline more
# difficult to separate.

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.45 * PAGE_WIDTH))
for i, (value, name) in enumerate(
    ((70.0, "white matter"), (110.0, "grey matter"), (300.0, "CSF"))
):
    decay = simulator.simulate(T2=value, M0=1.0, offset=FLOOR)
    ax.semilogy(
        TE, decay, "-o", ms=3, color=SERIES[i], label=f"{name}, T2 {value:.0f} ms"
    )
ax.axhline(FLOOR, color=MUTED, ls="--", lw=1, label="noise floor")
ax.set(xlabel="TE (ms)", ylabel="signal (a.u.)")
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Nonlinear fit
# -------------
#
# Specify the unknown parameters and bounds with :class:`~blochsim.ModelOperator`.
# The bounds use a transformed variable rather than clipping the iterates. M0
# is an explicit real parameter in the decay, so disable the additional complex
# amplitude.
BOUNDS = {"T2": (10.0, 500.0), "M0": (0.1, 2.0), "offset": (0.0, 0.2)}
START = {"T2": 100.0, "M0": 1.0, "offset": 0.02}

operator = ModelOperator(simulator, *BOUNDS, bounds=BOUNDS, amplitude=False)

# %%
# bartorch's :func:`~bartorch.apps.mobafit` uses a voxelwise Levenberg-Marquardt
# fit. Each voxel has its own damping and convergence decision.
# :class:`bartorch.nlop.SignalModel` adapts the BlochSim model to bartorch's
# contrast-first image layout.
model = nlop.SignalModel(operator, (measured.shape[0],))
maps = apps.mobafit(
    measured.mT, model, **START
)  # {"T2": ..., "M0": ..., "offset": ...}


# sphinx_gallery_start_ignore
def fitted(unknown):
    """Fit these parameters, holding the rest of the model at the truth."""
    fixed = {name: START[name] for name in START if name not in unknown}
    if "offset" in fixed:
        fixed["offset"] = FLOOR
    problem = nlop.SignalModel(
        ModelOperator(
            simulator.bind(**fixed),
            *unknown,
            bounds={name: BOUNDS[name] for name in unknown},
            amplitude=False,
        ),
        (measured.shape[0],),
    )
    start = {name: START[name] for name in unknown}
    images = measured.mT.contiguous()
    apps.mobafit(images, problem, **start)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    best = float("inf")
    for _ in range(3):
        began = time.perf_counter()
        found = apps.mobafit(images, problem, **start)
        best = min(best, time.perf_counter() - began)
    peak = (
        torch.cuda.max_memory_allocated() / 2**20
        if torch.cuda.is_available()
        else float("nan")
    )
    return found, 0.0, best, 0.0, peak


two_maps, two_training, two_time, two_model, two_peak = fitted(("T2", "M0"))
three_maps, three_training, three_time, three_model, three_peak = fitted(
    ("T2", "M0", "offset")
)

print(
    f"fitted floor, median {float(three_maps['offset'].median()):.4f} against {FLOOR}"
)
# sphinx_gallery_end_ignore

# %%
# Dictionary match
# ----------------
#
# Normalize the atom and data signals before matching. The common positive scale
# is eliminated, but the ratio of the additive offset to M0 still affects the
# normalized shape. The first dictionary assumes zero offset.
T2_GRID = torch.logspace(1.0, np.log10(500.0), 400)

match = DictionaryMatcher(simulator.bind(M0=1.0, offset=0.0)).fit(T2=T2_GRID, seed=0)

# %%
# The second dictionary samples the offset relative to unit proton density,
# with 400 T2 values and 40 relative offset values. Scaling the selected atom
# then accounts for the amplitude.
offsets = torch.linspace(0.0, 0.15, 40)
grid_t2, grid_offset = torch.meshgrid(T2_GRID, offsets, indexing="ij")

wide = DictionaryMatcher(simulator.bind(M0=1.0)).fit(
    T2=grid_t2.reshape(-1), offset=grid_offset.reshape(-1), seed=0
)


# sphinx_gallery_start_ignore
def matched(floors):
    """Fit a matcher over T2, and over this many values of the offset."""
    if floors == 1:
        problem = DictionaryMatcher(simulator.bind(M0=1.0, offset=0.0))
        ranges = {"T2": T2_GRID}
        atoms = T2_GRID.numel()
    else:
        offsets = torch.linspace(0.0, 0.15, floors)
        grid_t2, grid_offset = torch.meshgrid(T2_GRID, offsets, indexing="ij")
        problem = DictionaryMatcher(simulator.bind(M0=1.0))
        ranges = {
            "T2": grid_t2.reshape(-1),
            "offset": grid_offset.reshape(-1),
        }
        atoms = grid_t2.numel()
    start = time.perf_counter()
    problem.fit(ranges, seed=0)
    training = time.perf_counter() - start
    maps, timing, peak = mapped(problem)
    return atoms, maps, training, timing, footprint(problem), peak


FLOOR_VALUES = (1, 10, 20, 40, 80)
matches = {floors: matched(floors) for floors in FLOOR_VALUES}
# sphinx_gallery_end_ignore

# %%
# Cost and accuracy
# -----------------
#
# Report the minimum of three mapping times after warm-up, the fitted model's
# stored tensor memory and, when CUDA is available, peak allocated GPU memory.
# Errors are median relative errors over the brain mask. The results describe
# this particular simulated experiment, not universal performance rankings.

# sphinx_gallery_start_ignore
print(
    f"\n{'method':<30}{'atoms':>8}{'train':>8}{'map':>8}{'model':>10}"
    f"{'peak':>10}{'T2':>8}"
)
print("-" * 82)
for floors in FLOOR_VALUES:
    atoms, found, training, timing, model, peak = matches[floors]
    name = "match, T2 only" if floors == 1 else f"match, T2 x {floors} offsets"
    print(
        f"{name:<30}{atoms:>8}{training:7.1f}s{timing:7.2f}s"
        f"{model:6.1f} MiB{held(peak)}{error(found['T2'], truth):7.1f}%"
    )
for name, training, timing, model, peak, found in (
    (
        "fit, T2 + M0, floor known",
        two_training,
        two_time,
        two_model,
        two_peak,
        two_maps,
    ),
    (
        "fit, T2 + M0 + offset",
        three_training,
        three_time,
        three_model,
        three_peak,
        three_maps,
    ),
):
    print(
        f"{name:<30}{'--':>8}{training:7.1f}s{timing:7.2f}s"
        f"{model:6.1f} MiB{held(peak)}{error(found['T2'], truth):7.1f}%"
    )
# sphinx_gallery_end_ignore

# %%
# Interpretation
# --------------
#
# The dictionary without an offset fits a different signal model from the one
# used to synthesize the data, leading to systematic T2 error. Allowing an
# additional parameter reduces model mismatch, but expands the dictionary.
# The nonlinear fit has a fixed number of unknowns and iteratively evaluates the
# signal and derivatives. It avoids a stored dictionary but may take more time
# and depend on the starting point. The trade-off depends on the parameter
# ranges, grid resolution, and hardware.

# sphinx_gallery_start_ignore
fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 0.4 * PAGE_WIDTH))
atoms = [matches[floors][0] for floors in FLOOR_VALUES]
axes[0].plot(
    atoms, [matches[f][3] for f in FLOOR_VALUES], "-o", color=SERIES[0], label="match"
)
axes[0].axhline(three_time, color=SERIES[1], ls="--", label="fit, 3 unknowns")
axes[0].set(
    xlabel="atoms in the dictionary",
    ylabel="time to map the slice (s)",
    xscale="log",
    yscale="log",
    title="time",
)
axes[1].plot(
    atoms, [matches[f][4] for f in FLOOR_VALUES], "-o", color=SERIES[0], label="match"
)
axes[1].set(
    xlabel="atoms in the dictionary",
    ylabel="estimator memory (MiB)",
    xscale="log",
    yscale="log",
    title="memory",
)
legend_outside(fig)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Maps
# ----
#
# Compare the estimated parameter maps and their absolute errors using shared
# windows for each parameter.

# sphinx_gallery_start_ignore
shown = {
    "match, T2": matches[1][1]["T2"],
    "match + offset": matches[40][1]["T2"],
    "fit, all three": three_maps["T2"],
}

cmap, limits, label = STYLE["T2"]
fig, axes = canvas(2, 1 + len(shown), mask.shape)
panel(axes[0, 0], T2_true, cmap, limits, title="truth")
axes[1, 0].set_visible(False)

residuals = {name: np.abs(painted(values) - T2_true) for name, values in shown.items()}
top = max(float(np.percentile(values[mask], 98)) for values in residuals.values())
for column, (name, values) in enumerate(shown.items(), start=1):
    found_map = panel(axes[0, column], painted(values), cmap, limits, title=name)
    error_map = panel(axes[1, column], residuals[name], "inferno", (0.0, top or 1.0))
scalebar(found_map, axes[0], label)
scalebar(error_map, axes[1, 1:], f"|error|, {label}")
plt.show()
# sphinx_gallery_end_ignore

# %%
# Limits
# ------
#
# The nonlinear fit has no general guarantee of reaching the global minimum.
# Initialization, bounds, noise and the parameterization affect convergence.
# Exhaustive dictionary matching finds the best sampled atom, not necessarily
# the best continuous parameter value.
#
# Equality constraints belong in the model, not in the bounds. Two fractions
# that sum to one are written with one as the unknown and the other as ``1 - f``
# inside the model, so the constraint holds at every iterate.
#
# Specification
# -------------
#
# A reproducible specification of this example:
#
# .. code-block:: text
#
#    With blochsim and bartorch, map T2 in BrainWeb subject 0, slice 90, from a
#    16-echo multi-echo spin echo (TE 10 to 200 ms) with a constant noise-floor
#    offset of 0.05 and Gaussian noise of 0.005. Fit T2, M0 and the offset with
#    bartorch's apps.mobafit over a blochsim ModelOperator (bounds T2 10-500 ms,
#    M0 0.1-2, offset 0-0.2).
#    Compare with a DictionaryMatcher over 400 log-spaced T2 values, without
#    the offset and with 10 to 80 offset values on the grid. Report mapping
#    time, estimator memory and median relative T2 error, and plot the maps.
