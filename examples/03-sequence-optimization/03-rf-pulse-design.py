"""
=========================================
RF pulse design by optimal control
=========================================

This example uses gradient-based optimal control through a spinor simulation
to design a slice-selective RF excitation [1]_. The objective is a transverse
magnetization magnitude near one in the passband over transmit scalings from
0.8 to 1.2, and near zero in the stopband. The pulse is dimensionless until a
physical duration and gradient are chosen.

**Learning objectives**

- Simulate a sampled RF pulse across the slice and across a range of B1.
- Optimize its samples by gradient descent through the simulation.
- Compare the designed and the initial slice profiles.

Prerequisites: Course lessons :doc:`../01-framework/01-first-simulation` and
:doc:`../01-framework/05-advanced-physics`.

.. [1] Conolly S, Nishimura D, Macovski A. Optimal control solutions to the
   magnetic resonance selective excitation problem. IEEE Trans Med Imaging
   1986;5(2):106-115.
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
# Pulse and slice
# ---------------
#
# Parameterize a 128-sample pulse by the RF rotation per sample in radians and
# slice position in units of slice thickness. Under a constant slice-select
# reference gradient the per-sample z rotation is ``2 pi TBW x / 128``. This
# normalized model does not set the physical RF amplitude, gradient amplitude
# or raster; those must be checked when translating the design to hardware.
# Start with a Hamming-windowed sinc normalized to a 90-degree flip.
import math

import torch

SAMPLES, TBW = 128, 4.0
x = torch.linspace(-2.0, 2.0, 161, dtype=torch.float64)
turn = 2 * math.pi * TBW / SAMPLES * x

t = torch.arange(SAMPLES, dtype=torch.float64) - (SAMPLES - 1) / 2
sinc = torch.sinc(TBW * t / SAMPLES) * (
    0.54 + 0.46 * torch.cos(2 * math.pi * t / SAMPLES)
)
start = sinc / sinc.sum() * (math.pi / 2)

# %%
# Transmit field
# --------------
#
# Simulate every spin at five transmit scalings, from 0.8 to 1.2 of nominal.
# ``compose_spinor`` multiplies the rotations of all samples into one spinor
# ``(a, b)`` per spin, and the transverse magnetization after a pulse applied
# to magnetization along +z is ``2 conj(a) b``:
from blochsim.sequence import compose_spinor

B1 = torch.tensor([0.8, 0.9, 1.0, 1.1, 1.2], dtype=torch.float64)


def excited(real, imag):
    """|Mxy| after the pulse, shape (B1, x)."""
    drive = (real + 1j * imag)[:, None, None] * B1[None, :, None]
    a, b = compose_spinor(drive, turn.expand(len(B1), -1))
    return (2 * a.conj() * b).abs()


# %%
# Cost
# ----
#
# Penalize deviations of transverse magnetization magnitude from one in the
# passband and from zero in the stopband. This does not constrain the phase of
# Mxy or distinguish inversion from equilibrium outside the slice; a full
# excitation specification would also constrain those quantities. A small
# relative RF-energy penalty regularizes the solution.
inside = (x.abs() < 0.4).double()
outside = (x.abs() > 0.75).double()


def cost(real, imag):
    transverse = excited(real, imag)
    miss = inside * (transverse - 1.0) ** 2 + outside * transverse**2
    energy = (real**2 + imag**2).sum() / (start**2).sum()
    return miss.sum() / (inside.sum() + outside.sum()) / len(B1) + 1e-4 * energy


# %%
# Optimization
# ------------
#
# Optimize the real and imaginary samples without a peak-amplitude constraint.
# For hardware use, constrain the magnitude of the complex RF envelope after
# conversion to physical B1, not merely its real and imaginary components
# independently. Also verify the actual slice profile, phase, gradient timing
# and SAR.
from blochsim.optim import SequenceDesign

design = SequenceDesign(
    cost, real=start.clone(), imag=torch.zeros(SAMPLES, dtype=torch.float64)
)
result = design.minimize(iterations=100, learning_rate=2e-4)
real, imag = result.parameters["real"], result.parameters["imag"]

with torch.no_grad():
    before = excited(start, torch.zeros_like(start))
    after = excited(real, imag)

# sphinx_gallery_start_ignore
fig, (left, middle, right) = plt.subplots(
    1, 3, figsize=(PAGE_WIDTH, 0.36 * PAGE_WIDTH), sharey=False
)
for k, (scaling, row_before, row_after) in enumerate(
    zip(B1, before, after, strict=True)
):
    left.plot(x, row_before, color=SERIES[k], label=f"B1 {float(scaling):.1f}")
    middle.plot(x, row_after, color=SERIES[k])
for axis, title in ((left, "starting sinc"), (middle, "optimized")):
    axis.set(title=title, xlabel="position (slice thicknesses)", ylim=(-0.02, 1.05))
left.set_ylabel(r"$|M_{xy}|$")
right.semilogy(result.loss.numpy(), color=MUTED)
right.set(title="cost", xlabel="iteration")
legend_outside(fig)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The profiles compare transverse magnetization magnitude for each transmit
# scaling. The passband mean below summarizes magnitude robustness, not phase
# uniformity or a scanner-ready waveform.
centre = inside.bool()
for label, profile in (("starting sinc", before), ("optimized", after)):
    mean = profile[:, centre].mean(dim=1)
    print(f"{label:>14}: {[round(float(v), 3) for v in mean]}")

# %%
# Specification
# -------------
#
# A reproducible specification of this example:
#
# .. code-block:: text
#
#    With blochsim, design a 128-sample slice-selective 90 degree excitation
#    with time-bandwidth product 4, starting from a Hamming-windowed sinc.
#    Simulate each spin at B1 scalings 0.8 to 1.2 with compose_spinor. Minimize
#    the squared miss from |Mxy| = 1 inside the slice and 0 outside, plus a
#    small energy penalty, with SequenceDesign over the real and imaginary
#    parts of the samples. Report the mean |Mxy| in the slice at each B1,
#    before and after.
