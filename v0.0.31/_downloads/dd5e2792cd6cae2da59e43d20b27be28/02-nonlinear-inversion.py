"""
================================
Nonlinear inversion from k-space
================================

This example reconstructs T2 directly from undersampled radial k-space and
compares the result with gridding followed by dictionary matching.

The general multicoil forward model is

.. math::

   F = P \\, \\mathcal{F} \\, C \\, M

with sampling :math:`P`, Fourier encoding :math:`\\mathcal{F}`, coil
sensitivities :math:`C` and the voxelwise signal model :math:`M` [1]_.
:class:`~blochsim.ModelOperator` defines the signal model and derivatives;
bartorch provides encoding and the Gauss-Newton solver. Here we use a single
coil, estimate T2 and complex amplitude, and apply regularized Gauss-Newton
iterations. The nonlinear inversion depends on initialization and model
accuracy.

**Learning objectives**

- Wrap a simulator as a signal model with `ModelOperator`.
- Reconstruct T2 maps from k-space with bartorch's Gauss-Newton solver.
- Compare the result with gridding followed by a fit.

Prerequisites: Course lessons :doc:`../01-framework/01-first-simulation` and
:doc:`../01-framework/03-custom-signal-model`.
"""

# %%
# .. colab-link::
#    :needs_gpu: 1
#
#    !pip install blochsim bartorch matplotlib brainweb-dl cmap
#    !wget --quiet --no-clobber https://raw.githubusercontent.com/pulserver/blochsim/main/docs/figure_style.py

# %%
# Setup
# -----
#
# blochsim simulates the signal. bartorch provides the non-uniform Fourier
# transform, the nonlinear operator that carries the signal model into BART, and
# the iteratively regularized Gauss-Newton solver.
import time

import numpy as np
import torch

from bartorch import linop, nlop

from blochsim import ModelOperator
from blochsim.estimators import DictionaryMatcher
from blochsim.simulators import MultiEchoSimulator

# sphinx_gallery_start_ignore
import csv
import warnings
from pathlib import Path

import brainweb_dl
import matplotlib.pyplot as plt
from brainweb_dl import get_mri
from cmap import Colormap

from figure_style import PAGE_WIDTH, SERIES

warnings.filterwarnings("ignore")

# The window stops short of CSF, so white and grey matter fill the scale.
NAVIA = Colormap("crameri:navia").to_matplotlib()
T2_WINDOW = (0.0, 120.0)
BAR_WIDTH = 0.8
PANEL = (PAGE_WIDTH - BAR_WIDTH) / 4


def panel(axis, values, cmap, limits, title=None):
    handle = axis.imshow(
        values, cmap=cmap, vmin=limits[0], vmax=limits[1], origin="upper"
    )
    axis.set_xticks([])
    axis.set_yticks([])
    if title is not None:
        axis.set_title(title)
    return handle


def scalebar(handle, axes, label):
    axes = list(np.ravel(axes))
    axes[0].figure.colorbar(handle, ax=axes, label=label, shrink=0.92, aspect=20)


def canvas(rows, columns, shape):
    return plt.subplots(
        rows,
        columns,
        squeeze=False,
        figsize=(
            columns * PANEL + BAR_WIDTH,
            PANEL * shape[0] / shape[1] * rows + 0.6,
        ),
    )


# sphinx_gallery_end_ignore

# %%
# The experiment is a 96 x 96 matrix read as 16 radial spokes of 192 samples per
# echo, with 8 echoes. The baseline estimator uses a rank-3 temporal basis.
SIZE = 96
ECHOES = 8
SPOKES = 16
SAMPLES = 192
RANK = 3
STEPS = 8  # Gauss-Newton iterations
CG_ITERATIONS = 20  # conjugate-gradient iterations per linearized problem
ALPHA = 1e-3  # initial damping, halved at every iteration

# The simulation and the transform run on a GPU when one is available.
device = "cuda" if torch.cuda.is_available() else "cpu"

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
rows = list(csv.DictReader(table.open()))
tissue_T2 = np.array([float(r["T2 (ms)"]) for r in rows])[list(BRAIN_TISSUES)]
tissue_PD = np.array([float(r["PD (ms)"]) for r in rows])[list(BRAIN_TISSUES)]

fractions = get_mri(sub_id=0, contrast="fuzzy")[SLICE].astype(np.float32)
fractions = fractions[..., list(BRAIN_TISSUES)]
# Anterior at the top of every figure.
fractions = np.flipud(fractions).copy()
occupancy = fractions.sum(-1)
share = np.maximum(occupancy, 1e-6)


def resampled(values):
    grid = torch.as_tensor(np.asarray(values, np.float32))[None, None]
    return torch.nn.functional.interpolate(
        grid, size=(SIZE, SIZE), mode="bilinear", align_corners=False
    )[0, 0].to(device)


T2_true = resampled(np.where(occupancy > 0.5, fractions @ tissue_T2 / share, 0.0))
M0_true = resampled(np.where(occupancy > 0.5, fractions @ tissue_PD, 0.0))
brain = resampled((occupancy > 0.5).astype(np.float32)) > 0.5
T2_true = torch.where(
    brain, T2_true.clamp(20.0, 400.0), torch.tensor(20.0, device=device)
)
# sphinx_gallery_end_ignore

# %%
# Sequence and sampling
# ---------------------
#
# The sequence is a multi-echo spin echo with eight echoes from 10 to 150 ms.
# Simulating it over the T2 map gives one image per echo, scaled by the proton
# density:
TE = torch.linspace(10.0, 150.0, ECHOES)
simulator = MultiEchoSimulator(TE=TE)

images = (
    torch.as_tensor(simulator.to(device).simulate(T2=T2_true)).to(torch.complex64)
    * M0_true.to(torch.complex64)[..., None]
)

# %%
# Each echo has 16 radial spokes of 192 samples. Golden-angle progression
# across the echo trains provides complementary coverage. Relative to the
# rough radial Nyquist estimate of :math:`\pi N/2` spokes, angular sampling is
# about ninefold below Nyquist for :math:`N=96`.
#
# The trajectory is in grid units with shape ``(echoes, spokes, samples, 2)``.
# Stack a separate single-coil :class:`bartorch.linop.NUFFT` for each echo using
# :func:`bartorch.linop.block_diag`.
golden = torch.pi * (3.0 - 5.0**0.5)
angle = golden * torch.arange(ECHOES * SPOKES).reshape(ECHOES, SPOKES, 1)
radius = torch.linspace(-SIZE / 2, SIZE / 2, SAMPLES + 1)[:-1]
trajectory = torch.stack(
    (radius * torch.cos(angle), radius * torch.sin(angle)), dim=-1
).to(device)

encoding = linop.block_diag(
    [
        linop.NUFFT(trajectory[echo : echo + 1], image_shape=(1, SIZE, SIZE))
        for echo in range(ECHOES)
    ]
)
kspace = encoding(images.movedim(-1, 0).contiguous())

# %%
# Apply a radial density weight before the adjoint to form the gridding
# baseline. Scale measured k-space and the resulting images by the peak
# magnitude of this baseline before fitting.
ramp = (radius.abs() + 0.5).to(device) / (SIZE / 2)
gridded = encoding.H(kspace * ramp).movedim(0, -1)
scale = float(gridded.abs().max())
kspace, gridded = kspace / scale, gridded / scale

# sphinx_gallery_start_ignore
print(f"{SPOKES} spokes per echo: {0.5 * np.pi * SIZE / SPOKES:.0f}x undersampled")

figure, axes = plt.subplots(1, 3, figsize=(PAGE_WIDTH, 0.3 * PAGE_WIDTH))
for axis, values, cmap, limits, label, title in (
    (axes[0], T2_true, NAVIA, T2_WINDOW, "T2 [ms]", "ground truth"),
    (axes[1], M0_true, "gray", (0.0, 1.0), "M0", "proton density"),
):
    handle = panel(axis, values.cpu().numpy(), cmap, limits, title=title)
    figure.colorbar(handle, ax=axis, label=label, fraction=0.046, pad=0.03)
    axis.set_box_aspect(1)
for shade, echo in enumerate((0, ECHOES // 2, ECHOES - 1)):
    arm = trajectory[echo].cpu().numpy()
    for spoke in range(SPOKES):
        axes[2].plot(
            arm[spoke, :, 0],
            arm[spoke, :, 1],
            lw=0.4,
            color=SERIES[shade],
        )
axes[2].set(xlabel="$k_x$", ylabel="$k_y$", title="3 of 8 echoes")
axes[2].set_box_aspect(1)
bar = figure.colorbar(handle, ax=axes[2], fraction=0.046, pad=0.03)
bar.ax.set_visible(False)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Gridding baseline
# -----------------
#
# Estimate T2 from the gridded echo images using a dictionary compressed to
# rank three. The model-based reconstruction instead estimates parameter maps
# directly without forming independent echo images.
grid = torch.linspace(20.0, 400.0, 500)
mapping = DictionaryMatcher(simulator).fit(T2=grid, M0=1.0, rank=RANK, seed=0)

# sphinx_gallery_start_ignore
print(
    f"rank {RANK} of {ECHOES} keeps {mapping.subspace.retained_energy:.6f} of the signal"
)


def clock():
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def report(name, seconds, found):
    error = (found[brain] - T2_true[brain]).abs()
    print(
        f"{name:<20} {seconds:5.1f}s   "
        f"T2 error {float(error.mean()):5.1f} ms "
        f"({100 * float((error / T2_true[brain]).mean()):4.1f}%)"
    )
    return found


started = clock()
# sphinx_gallery_end_ignore
adjoint = mapping(gridded)["T2"]
# sphinx_gallery_start_ignore
report("adjoint per echo", clock() - started, adjoint)
# sphinx_gallery_end_ignore

# %%
# Each echo is angularly undersampled. The gridded image is a density-compensated
# adjoint, not an inverse. The nonlinear inversion uses the shared signal model
# to constrain the images across echoes.
#
# Signal model
# ------------
#
# Use :class:`~blochsim.ModelOperator` to specify the unknown T2 and complex
# amplitude; the latter includes proton density and receive phase. Transform
# T2 to an unconstrained variable within the requested physical bounds. This
# prevents out-of-range iterates but does not guarantee identifiability.
operator = ModelOperator(simulator.to(device), "T2", bounds={"T2": (20.0, 400.0)})

# %%
# Adapt the BlochSim model with :class:`bartorch.nlop.SignalModel` to the
# contrast-first encoding layout. Initialize T2 uniformly and the complex
# amplitude with the first gridded echo. This is a practical starting point,
# not a guarantee of a well-conditioned nonlinear fit.
M = nlop.SignalModel(operator, (SIZE, SIZE))
initial = M.initial(T2=100.0, amplitude=gridded[..., 0]).to(device)

# %%
# Gauss-Newton solve
# ------------------
#
# Compose ``encoding @ M``. Each IRGNM iteration linearizes this nonlinear
# forward operator, approximately solves a regularized linear problem by
# conjugate gradients, and updates the parameter estimate with decreasing
# damping. The signal model supplies Jacobian products without forming a full
# encoding Jacobian.

# sphinx_gallery_start_ignore
started = clock()
# sphinx_gallery_end_ignore
found = nlop.irgnm(
    kspace,
    encoding @ M,
    x0=initial,
    iterations=STEPS,
    alpha=ALPHA,
    cg_maxiter=CG_ITERATIONS,
)

modelled = M.split(found)["T2"]

# sphinx_gallery_start_ignore
report("model-based", clock() - started, modelled)
# sphinx_gallery_end_ignore

# %%
# ``M.split`` converts the solved coefficients into maps in physical units.
#
# Time and memory
# ---------------
#
# Measure the linearized forward and adjoint products to compare the cost of
# the signal-model derivative and the Fourier encoding. These timings depend
# on problem size and hardware.
point = operator.initial((SIZE, SIZE), T2=100.0).to(device)
tangent = torch.randn_like(point)
predicted = operator.A_jvp(point, tangent)
adjoint_image = encoding.H(kspace).movedim(0, -1)

# sphinx_gallery_start_ignore


def timed(call, repeats=5):
    call()  # the first call plans the transforms
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        call()
    if device == "cuda":
        torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - start) / repeats


print(f"per conjugate-gradient step, {operator.channels} channels solved for:")
print(f"  model    J  v   {timed(lambda: operator.A_jvp(point, tangent)):6.1f} ms")
print(
    f"  model    J^H v  {timed(lambda: operator.A_vjp(point, adjoint_image)):6.1f} ms"
)
image_stack = predicted.movedim(-1, 0).contiguous()
print(f"  encoding A      {timed(lambda: encoding(image_stack)):6.1f} ms")
print(f"  encoding A^H    {timed(lambda: encoding.H(kspace)):6.1f} ms")

blocks = operator.jacobian(point)
print(
    f"the Jacobian this avoids holding: "
    f"{blocks.numel() * 8 / 2**20:.1f} MiB, against "
    f"{predicted.numel() * 8 / 2**20:.1f} MiB for a signal"
)
# sphinx_gallery_end_ignore

# %%
# The products avoid constructing a dense Jacobian of the full encoded
# problem. The memory savings depend on the implementation of the signal
# model and encoding.
#
# Maps
# ----
#
# Compare the T2 map obtained from gridding with that from nonlinear inversion,
# using a common display scale [2]_.

# sphinx_gallery_start_ignore
shown = (
    ("truth", T2_true),
    ("adjoint", adjoint),
    ("model-based", modelled),
)

figure, axes = plt.subplots(
    2,
    len(shown),
    squeeze=False,
    figsize=(len(shown) * PANEL + BAR_WIDTH, PANEL * 2 + 0.6),
)
axes[1, 0].set_visible(False)
for column, (title, values) in enumerate(shown):
    picture = torch.where(brain, values, torch.tensor(0.0, device=device))
    estimate = panel(axes[0, column], picture.cpu().numpy(), NAVIA, T2_WINDOW, title)
    if column == 0:
        continue
    difference = torch.where(
        brain, (values - T2_true).abs(), torch.tensor(0.0, device=device)
    )
    error = panel(axes[1, column], difference.cpu().numpy(), "inferno", (0, 80))
scalebar(estimate, axes[0], "T2 [ms]")
scalebar(error, axes[1, 1:], "|error| [ms]")
plt.show()
# sphinx_gallery_end_ignore

# %%
# Alternative signal model
# ------------------------
#
# The model is the only part that names a relaxation time, and it is an ordinary
# :class:`~blochsim.Simulator`, the object used in the fitting and design
# Applications. Water-fat separation, T2* with a field map or a Look-Locker
# inversion recovery each require a different simulator. The operator, the loop
# and the encoding are unchanged.
#
# References
# ----------
#
# .. [1] Wang X, Tan Z, Scholand N, Roeloffs V, Uecker M. Physics-based
#        reconstruction methods for magnetic resonance imaging. Phil Trans R Soc
#        A 379:20200196 (2021).
# .. [2] Fuderer M, et al. Recommended colour maps for relaxation parameter
#        maps. Magn Reson Med (2025).
#
# Specification
# -------------
#
# What this Application did, stated the way you would ask an agent for it:
#
# .. code-block:: text
#
#    With blochsim and bartorch, simulate an 8-echo multi-echo spin echo (TE 10
#    to 150 ms) on a BrainWeb T2 phantom of 96 x 96 voxels, sampled by 16
#    golden-angle radial spokes per echo. Reconstruct T2 two ways: gridding
#    followed by a dictionary match, and a blochsim ModelOperator over the
#    simulator with T2 bounded to 20-400 ms, wrapped as bartorch's
#    nlop.SignalModel under linop.NUFFT and solved by nlop.irgnm from a T2 of
#    100 ms.
#    Report time and mean T2 error over the brain, the time of each Jacobian
#    product, and the size of the Jacobian that the operator avoids storing.
