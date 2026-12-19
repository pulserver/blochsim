"""
===============================
Echo train design for sharpness
===============================

Variable refocusing flip angles can modify the modulation of k-space along a
long fast spin-echo train. This example optimizes the flip-angle schedule using
a simplified sharpness, contrast and RF-energy cost [1]_, then extends the
parameterization to a segmented 3D protocol with shot-dependent TR and ETL.
The result illustrates pulse-sequence optimization, not a scanner-validated
protocol.

**Learning objectives**

- Write a cost for blur, contrast and RF power from a simulated echo train.
- Optimize refocusing angles with `SequenceDesign` and `Bounded`.
- Extend the design to a segmented 3D protocol with per-shot parameters.

Prerequisites: Course lesson :doc:`../01-framework/01-first-simulation`.
"""

# %%
# .. colab-link::
#    :needs_gpu: 0
#
#    !pip install blochsim matplotlib
#    !wget --quiet --no-clobber https://raw.githubusercontent.com/pulserver/blochsim/main/docs/figure_style.py

# sphinx_gallery_start_ignore
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np

from figure_style import MUTED, PAGE_WIDTH, SERIES, legend_outside

warnings.filterwarnings("ignore")
# sphinx_gallery_end_ignore

# %%
# Design problem
# --------------
#
# Fix the tissue properties in the simulator, define a differentiable cost from
# its signals and use :class:`~blochsim.optim.SequenceDesign` to adjust bounded
# sequence parameters. Here we consider three representative knee tissues,
# with relaxation times in milliseconds, to balance fluid-to-cartilage contrast
# and signal modulation.
import torch

from blochsim.optim import Bounded, SequenceDesign
from blochsim.simulators import FSESimulator

TISSUES = {
    #            cartilage  muscle  synovial fluid
    "T1": [1200.0, 1420.0, 3600.0],
    "T2": [35.0, 30.0, 250.0],
}
CARTILAGE, MUSCLE, FLUID = 0, 1, 2

# %%
# Blur
# ----
#
# For this simplified model, echo order follows one phase-encoding direction.
# The echo amplitudes weight the k-space lines; their inverse Fourier transform
# is the tissue-dependent point-spread function. The following finite-difference
# cost approximates a width measure using the normalized squared slope of the
# modulation. It is a proxy, not the exact PSF width for arbitrary sampling or
# echo ordering.
#
# ``signal`` has shape ``(shots, tissues, echoes)``; ``acquired`` is a mask with
# shape ``(shots, echoes)``. The proxy is normalized by the number of echoes.


def blur(signal, acquired):
    pair = acquired[:, None, :-1] * acquired[:, None, 1:]
    step = torch.diff(signal, dim=-1) * pair
    energy = (signal * acquired[:, None, :]).square().sum(-1).clamp_min(1e-12)
    lines = acquired.sum(-1)[:, None]
    return lines / (2 * torch.pi) * (step.square().sum(-1) / energy).sqrt()


# %%
# Echo train
# ----------
#
# Parameterize the 120 refocusing angles by the early-train angle (echo 5),
# the angle at the central k-space echo, and the shared first and last angle.
# The schedule interpolates these values. We optimize them independently, so
# they need not be ordered by magnitude. Their combined effect determines
# the transient signal, contrast and RF-energy proxy.
ESP_MS = 5.0
ECHOES = 120
CENTRE_ECHO = 24

one_train = FSESimulator(ESP=ESP_MS, states=12, **TISSUES)
echo = torch.arange(1, ECHOES + 1, dtype=torch.float32)


def ramp(index, start, stop, first, last):
    """A smooth step from ``first`` to ``last`` between two echo indices."""
    span = ((index - start) / (stop - start).clamp_min(1e-3)).clamp(0.0, 1.0)
    return first + (last - first) * span.square() * (3.0 - 2.0 * span)


def shape(index, control, length, centre_echo):
    """Refocusing angles of a train of ``length`` echoes.

    ``control`` is ``(shots, 3)``: the early-train, central-echo and endpoint
    angles. ``centre_echo`` is the echo that samples the centre of the shot's
    k-space band.
    """
    low, middle, high = control[:, 0:1], control[:, 1:2], control[:, 2:3]
    settled = torch.full_like(low, 5.0)
    sampled = torch.full_like(low, float(centre_echo))
    return torch.where(
        index <= 5,
        ramp(index, torch.ones_like(low), settled, high, low),
        torch.where(
            index <= centre_echo,
            ramp(index, settled, sampled, low, middle),
            ramp(index, sampled, length, middle, high),
        ),
    )


# %%
# Cost
# ----
#
# Balance the blur proxy, fluid-cartilage contrast and a relative RF-energy
# proxy. For equal pulse durations and shapes, the sum of squared flip angles
# is proportional to RF energy at fixed transmit calibration. Dividing by TR
# gives a mean-power proxy; it is not a scanner SAR calculation.
LOWEST = torch.tensor([20.0, 30.0, 60.0])
HIGHEST = torch.tensor([90.0, 160.0, 170.0])
PRESCRIBED = torch.tensor([[50.0, 90.0, 150.0]])

ALWAYS = torch.ones(1, ECHOES)


def power(flip, acquired, TR_ms):
    energy = ((flip / 180.0).square() * acquired).sum(-1)
    return energy / (TR_ms.squeeze(-1) * 1e-3)


# %%
# Penalize RF-energy proxy values above the reference train's value. This is a
# soft penalty, not a hard constraint. The relative weights determine the
# trade-off between the three terms.
POWER_BUDGET = power(
    shape(echo, PRESCRIBED, torch.full((1, 1), float(ECHOES)), CENTRE_ECHO),
    ALWAYS,
    torch.full((1, 1), 1800.0),
).mean()


def single_train(control):
    flip = shape(echo, control, torch.full_like(control[:, :1], ECHOES), CENTRE_ECHO)
    signal = one_train.simulate(flip=flip, TR=1800.0).abs()
    at_centre = signal[:, :, CENTRE_ECHO - 1]
    contrast = at_centre[:, FLUID] - at_centre[:, CARTILAGE]
    deposited = power(flip, ALWAYS, torch.full_like(control[:, :1], 1800.0))
    return (
        blur(signal, ALWAYS).mean()
        - 12.0 * contrast.mean()
        + 20.0 * torch.relu(deposited.mean() / POWER_BUDGET - 1.0)
    )


# %%
# Optimization
# ------------
#
# Initialize the schedule at early-train, central and endpoint angles of 50, 90 and
# 150 degrees. :class:`~blochsim.optim.Bounded` limits these design variables
# to the illustrative intervals below; it does not enforce hardware safety.
design = SequenceDesign(single_train, control=Bounded(PRESCRIBED, LOWEST, HIGHEST))

# sphinx_gallery_start_ignore
# One call resolves the structure of the protocol and holds it, so the clock
# below measures the design alone.
design.minimize(iterations=1)
start = time.perf_counter()
# sphinx_gallery_end_ignore
one = design.minimize(iterations=25, learning_rate=0.3)

# sphinx_gallery_start_ignore
one_elapsed = time.perf_counter() - start
print(
    f"one train of {ECHOES} echoes designed in {one_elapsed:.2f} s, "
    f"{1000 * one_elapsed / 25:.1f} ms per iteration"
)
# sphinx_gallery_end_ignore

# %%
# Simulate the prescribed and the designed trains, and compare the angles, the
# signal and the point spread:
LENGTH = torch.full((1, 1), float(ECHOES))
prescribed_flip = shape(echo, PRESCRIBED, LENGTH, CENTRE_ECHO)
designed_flip = shape(echo, one.parameters["control"], LENGTH, CENTRE_ECHO)
prescribed_signal = one_train.simulate(flip=prescribed_flip, TR=1800.0).abs()
designed_signal = one_train.simulate(flip=designed_flip, TR=1800.0).abs()

# sphinx_gallery_start_ignore
for label, angles, signal in (
    ("prescribed", PRESCRIBED, prescribed_signal),
    ("designed", one.parameters["control"], designed_signal),
):
    at_centre = signal[:, :, CENTRE_ECHO - 1]
    print(
        f"{label:<11}"
        f" early {float(angles[0, 0]):>5.1f}  centre {float(angles[0, 1]):>5.1f}"
        f"  end {float(angles[0, 2]):>5.1f} deg"
        f" | blur {float(blur(signal, ALWAYS).mean()):>4.2f} px"
        f" | fluid - cartilage "
        f"{float(at_centre[0, FLUID] - at_centre[0, CARTILAGE]):>5.3f}"
    )

fig, axes = plt.subplots(1, 3, figsize=(PAGE_WIDTH, 0.4 * PAGE_WIDTH))
echo_index = np.arange(1, ECHOES + 1)
pixel = np.arange(ECHOES) - ECHOES // 2

axes[0].plot(
    echo_index,
    prescribed_flip[0].numpy(force=True),
    "--",
    color=MUTED,
    label="prescribed",
)
axes[0].plot(
    echo_index,
    designed_flip[0].numpy(force=True),
    color=SERIES[0],
    label="designed",
)
axes[0].set(xlabel="echo", ylabel="refocusing angle (deg)", title="train")

# Dashed is prescribed and solid is designed, as in the panel beside it, so
# the colour carries the tissue.
for tissue, name, colour in (
    (CARTILAGE, "cartilage", SERIES[1]),
    (FLUID, "synovial fluid", SERIES[2]),
):
    axes[1].plot(
        echo_index,
        prescribed_signal[0, tissue].numpy(force=True),
        "--",
        color=colour,
        alpha=0.6,
    )
    axes[1].plot(
        echo_index,
        designed_signal[0, tissue].numpy(force=True),
        color=colour,
        label=name,
    )
axes[1].set(xlabel="echo", ylabel="|signal| (a.u.)", title="k-space modulation")


def spread(modulation):
    return torch.fft.fftshift(torch.fft.fft(modulation, dim=-1).abs().square(), dim=-1)


for label, signal, style, colour in (
    ("prescribed", prescribed_signal, "--", MUTED),
    ("designed", designed_signal, "-", SERIES[0]),
):
    psf = spread(signal[0, CARTILAGE])
    axes[2].semilogy(
        pixel, (psf / psf.max()).numpy(force=True), style, color=colour, label=label
    )
axes[2].set(
    xlabel="pixel", ylabel="PSF (normalized)", title="cartilage", ylim=(1e-5, 2.0)
)
legend_outside(fig)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Compare the two trains using the same tissue model and phase encoding.
#
# Image
# -----
#
# For each tissue, multiply its Fourier-transformed contribution along the
# phase-encoding axis by the echo amplitude assigned to each k-space line,
# then transform back. The toy knee phantom contains thin fluid structures
# and cartilage. No noise is added, so differences reflect the chosen echo
# modulation and finite sampling.

# sphinx_gallery_start_ignore
SIZE = ECHOES

rows, columns = torch.meshgrid(
    torch.arange(SIZE, dtype=torch.float32),
    torch.arange(SIZE, dtype=torch.float32),
    indexing="ij",
)
middle = SIZE / 2 - 0.5
inside = ((rows - middle) / 54.0) ** 2 + ((columns - middle) / 44.0) ** 2 < 1.0


def band(low, high):
    return inside & (rows >= low) & (rows < high)


fluid_map = band(39, 41)
for top, thickness in ((70, 5), (81, 3), (90, 2), (97, 1)):
    fluid_map = fluid_map | band(top, top + thickness)
cartilage_map = band(26, 54) & ~fluid_map
muscle_map = inside & ~cartilage_map & ~fluid_map

# One mask per tissue, in the order the simulator returns them.
PHANTOM = torch.stack([cartilage_map, muscle_map, fluid_map]).to(torch.complex64)


def imaged(signal):
    """Image from ``(1, tissues, echoes)`` magnitudes, phase encoding down."""
    spectrum = torch.zeros(SIZE, SIZE, dtype=torch.complex64)
    for tissue, component in enumerate(PHANTOM):
        # The echo that samples the centre of k-space belongs at ky = 0.
        along_ky = torch.roll(signal[0, tissue].to(torch.complex64), -(CENTRE_ECHO - 1))
        spectrum = spectrum + torch.fft.fft(component, dim=0) * along_ky[:, None]
    return torch.fft.ifft(spectrum, dim=0).abs()


prescribed_image = imaged(prescribed_signal)
designed_image = imaged(designed_signal)
scale = float(prescribed_image.max())

VIEW = (slice(6, 114), slice(12, 108))

fig, axes = plt.subplots(1, 3, figsize=(PAGE_WIDTH, 0.4 * PAGE_WIDTH))
for axis, picture, title in (
    (axes[0], prescribed_image, "prescribed"),
    (axes[1], designed_image, "designed"),
):
    axis.imshow(
        (picture[VIEW] / scale).numpy(force=True), cmap="gray", vmin=0.0, vmax=0.85
    )
    axis.set(title=title, xticks=[], yticks=[])
    axis.set_box_aspect(1)

profile = slice(64, 104)
column = SIZE // 2
rows_shown = np.arange(profile.start, profile.stop)
axes[2].plot(
    rows_shown,
    (prescribed_image[profile, column] / scale).numpy(force=True),
    "--",
    color=MUTED,
    label="prescribed",
)
axes[2].plot(
    rows_shown,
    (designed_image[profile, column] / scale).numpy(force=True),
    color=SERIES[0],
    label="designed",
)
axes[2].set(xlabel="row", ylabel="signal (normalized)", title="through the bars")
axes[2].set_box_aspect(1)
legend_outside(axes[2])
plt.show()
# sphinx_gallery_end_ignore

# %%
# Interpret the joint line and the thin bars using the plotted PSFs and
# central-echo contrast. Finite sampling and the echo modulation both affect
# ringing and resolution. A reduction in the numerical width proxy alone is
# not a guarantee of clinically improved resolution or scanner-safe RF power.
#
# Segmented protocol
# ------------------
#
# A segmented 3D FSE acquisition fills k-space over multiple echo trains. Its
# contrast and PSF depend jointly on the echo ordering and signal modulation.
# Here we approximate shot position by its radial distance in the phase-encode
# plane [2]_. Interpolate TR, train length and the three flip-angle parameters
# between central and peripheral shots.
ESP_SPACE_MS = 3.5
TE_MS = 28.0
TE_ECHO = round(TE_MS / ESP_SPACE_MS)
GRID = 64  # padded echo axis, at least as long as the longest train

# 320 x 240 phase-encode matrix, CAIPIRINHA 4, elliptical scanning.
LINES = round(320 * 240 / 4 * torch.pi / 4)
BUDGET_S = 300.0

SAMPLES = 16
protocol_shots = FSESimulator(ESP=ESP_SPACE_MS, states=12, **TISSUES)
grid_echo = torch.arange(1, GRID + 1, dtype=torch.float32)

# Each sampled radius stands for the shots at that distance from the centre of
# k-space. Their number grows with radius, which is the area element of the
# phase-encode plane.
radius = (torch.arange(SAMPLES, dtype=torch.float32) + 0.5) / SAMPLES
density = 2 * radius / (2 * radius).sum()
cubic = (3 * radius.square() - 2 * radius.pow(3))[:, None]


def transition(centre, periphery):
    return centre + (periphery - centre) * cubic


# %%
# During optimization, train length is relaxed to a continuous variable and
# represented by a smooth mask on a fixed-length echo axis. An angle floor
# avoids singular gradients at exactly zero. A realizable protocol would need
# integer train lengths, explicit echo ordering and timing validation.
FLOOR = 1e-6


def protocol(
    centre_control, edge_control, centre_length, edge_length, centre_TR, edge_TR
):
    control = transition(centre_control, edge_control)
    length = transition(centre_length, edge_length)
    TR = transition(centre_TR, edge_TR)
    acquired = torch.sigmoid(length - grid_echo).clamp_min(FLOOR)
    flip = shape(grid_echo, control, length, TE_ECHO) * acquired
    return flip, TR, length, acquired


# %%
# Approximate scan duration from the number of phase-encode lines, weighted
# train lengths and TR. The radial weighting approximates the distribution of
# shots over the phase-encoding plane rather than constructing the actual
# sampling schedule.


def measure(**design):
    """Everything the cost reads, from one batched simulation of all shots."""
    flip, TR, length, acquired = protocol(**design)
    signal = protocol_shots.simulate(flip=flip, TR=TR).abs()
    shots = LINES / (density * acquired.sum(-1)).sum()
    scan_s = shots * (density * TR.squeeze(-1)).sum() * 1e-3
    return signal, flip, TR, length, acquired, shots, scan_s


def deposited(flip, acquired, TR):
    return (density * power(flip, acquired, TR)).sum()


# The exam may spend the power the prescription deposits.
PRESCRIBED_PROTOCOL = protocol(
    PRESCRIBED,
    PRESCRIBED,
    torch.tensor([[45.0]]),
    torch.tensor([[20.0]]),
    torch.tensor([[1800.0]]),
    torch.tensor([[150.0]]),
)
SPACE_POWER_BUDGET = deposited(
    PRESCRIBED_PROTOCOL[0], PRESCRIBED_PROTOCOL[3], PRESCRIBED_PROTOCOL[1]
)

# %%
# Weight the blur proxy toward peripheral shots and contrast toward central
# shots. Soft penalties discourage scan duration above the budget, train
# duration exceeding TR (including an allowance for preparation), and the RF
# proxy above the reference. The optimization does not enforce exact sequence
# feasibility.


def image_quality(**design):
    signal, flip, TR, length, acquired, shots, scan_s = measure(**design)
    at_centre = signal[:, :, TE_ECHO - 1]
    contrast = at_centre[:, FLUID] - at_centre[:, CARTILAGE]
    outer, inner = density * radius, density * (1.0 - radius)
    infeasible = torch.relu(
        length.squeeze(-1) * ESP_SPACE_MS + 60.0 - TR.squeeze(-1)
    ).mean()
    return (
        0.7 * (outer * blur(signal, acquired).mean(-1)).sum() / outer.sum()
        - 12.0 * (inner * contrast).sum() / inner.sum()
        + 20.0 * torch.relu(scan_s - BUDGET_S) / BUDGET_S
        + 10.0 * infeasible / 60.0
        + 20.0 * torch.relu(deposited(flip, acquired, TR) / SPACE_POWER_BUDGET - 1.0)
    )


# %%
# Start from the prescription of the abstract in [2]_: a 45-echo train at
# 1800 ms at the centre and a 20-echo train at 150 ms at the periphery:
PRESCRIPTION = {
    "centre_control": Bounded(PRESCRIBED, LOWEST, HIGHEST),
    "edge_control": Bounded(PRESCRIBED, LOWEST, HIGHEST),
    "centre_length": Bounded(torch.tensor([[45.0]]), 12.0, 60.0),
    "edge_length": Bounded(torch.tensor([[20.0]]), 12.0, 60.0),
    "centre_TR": Bounded(torch.tensor([[1800.0]]), 150.0, 2600.0),
    "edge_TR": Bounded(torch.tensor([[150.0]]), 150.0, 2600.0),
}

design = SequenceDesign(image_quality, **PRESCRIPTION)

# sphinx_gallery_start_ignore
design.minimize(iterations=1)
start = time.perf_counter()
# sphinx_gallery_end_ignore
many = design.minimize(iterations=40, learning_rate=0.2)

# sphinx_gallery_start_ignore
many_elapsed = time.perf_counter() - start
print(
    f"a whole protocol designed in {many_elapsed:.2f} s, "
    f"{1000 * many_elapsed / 40:.1f} ms per iteration"
)
# sphinx_gallery_end_ignore

# %%
# The number of shots follows from the echo train lengths. Compare the
# prescribed and the designed protocol:

# sphinx_gallery_start_ignore
prescribed = {name: value.initial for name, value in PRESCRIPTION.items()}
print("\n                centre of k-space          periphery")
print("                ETL     TR         ETL     TR       shots    scan")
for label, values in (("prescribed", prescribed), ("designed", many.parameters)):
    _, _, TR, length, _, shots, scan_s = measure(**values)
    print(
        f"{label:<12}"
        f" {float(length[0, 0]):>5.1f}  {float(TR[0, 0]):>5.0f} ms"
        f"  {float(length[-1, 0]):>7.1f}  {float(TR[-1, 0]):>4.0f} ms"
        f"  {float(shots):>7.0f}  {float(scan_s) / 60:>5.2f} min"
    )

print("\nrefocusing angles    early  centre-of-band    end")
for label, values in (
    ("prescribed", {"centre_control": PRESCRIBED, "edge_control": PRESCRIBED}),
    ("designed", many.parameters),
):
    for where, name in (("centre_control", "centre"), ("edge_control", "periphery")):
        angles = values[where][0]
        print(
            f"  {label + ', ' + name:<22}"
            + "".join(f"{float(value):>7.1f}" for value in angles)
        )

signal, flip, TR, length, acquired, shots, scan_s = measure(**many.parameters)
start_signal, start_flip, start_TR, start_length, start_acquired, _, _ = measure(
    **prescribed
)
at_centre = signal[:, :, TE_ECHO - 1]
start_at_centre = start_signal[:, :, TE_ECHO - 1]
width = blur(signal, acquired).mean(-1)
start_width = blur(start_signal, start_acquired).mean(-1)

print(
    f"\nfluid - cartilage at the centre "
    f"{float(start_at_centre[0, FLUID] - start_at_centre[0, CARTILAGE]):.3f}"
    f" -> {float(at_centre[0, FLUID] - at_centre[0, CARTILAGE]):.3f}"
)
print(
    f"blur at the periphery          {float(start_width[-1]):.2f}"
    f" -> {float(width[-1]):.2f} px"
)
print(
    f"RF power                       "
    f"{float(deposited(start_flip, start_acquired, start_TR)):.2f}"
    f" -> {float(deposited(flip, acquired, TR)):.2f}"
    f"  (budget {float(SPACE_POWER_BUDGET):.2f})"
)
# sphinx_gallery_end_ignore

# %%
# The traces show sampled shot radii with interpolated design parameters. This
# continuous representation does not construct an ordered k-space acquisition;
# rounding and assigning lines to shots may change the result.

# sphinx_gallery_start_ignore
fig, axes = plt.subplots(2, 3, figsize=(PAGE_WIDTH, 0.7 * PAGE_WIDTH))
colours = [SERIES[index % len(SERIES)] for index in range(SAMPLES)]
grid_index = np.arange(1, GRID + 1)
shown = (0, 5, 10, 15)

for shot in shown:
    live = acquired[shot] > 0.5
    axes[0, 0].plot(
        grid_index[live.numpy(force=True)],
        flip[shot][live].numpy(force=True),
        color=colours[shot],
        label=f"r = {float(radius[shot]):.2f}",
    )
axes[0, 0].set(xlabel="echo", ylabel="refocusing angle (deg)", title="designed trains")

for axis, prescribed_values, designed_values, ylabel, title in (
    (axes[0, 1], start_length[:, 0], length[:, 0], "echo train length", "length"),
    (
        axes[0, 2],
        start_TR[:, 0],
        TR[:, 0],
        "TR (ms)",
        f"scan {float(scan_s) / 60:.1f} min",
    ),
    (
        axes[1, 2],
        start_at_centre[:, FLUID] - start_at_centre[:, CARTILAGE],
        at_centre[:, FLUID] - at_centre[:, CARTILAGE],
        "fluid - cartilage",
        "contrast",
    ),
):
    axis.plot(
        radius.numpy(force=True),
        prescribed_values.numpy(force=True),
        "--",
        color=MUTED,
        label="prescribed",
    )
    axis.plot(
        radius.numpy(force=True),
        designed_values.numpy(force=True),
        color=SERIES[0],
        label="designed",
    )
    axis.set(xlabel="k-space radius", ylabel=ylabel, title=title)

for axis, tissue, name in (
    (axes[1, 0], CARTILAGE, "cartilage"),
    (axes[1, 1], FLUID, "synovial fluid"),
):
    for shot in shown:
        live = acquired[shot] > 0.5
        axis.plot(
            grid_index[live.numpy(force=True)],
            signal[shot, tissue][live].numpy(force=True),
            color=colours[shot],
        )
    axis.axvline(TE_ECHO, color=MUTED, ls=":", lw=1)
    axis.set(xlabel="echo", ylabel="|signal| (a.u.)", title=name)
legend_outside(fig)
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
#    With blochsim, design the refocusing angles of a 120-echo fast spin echo
#    for a knee (cartilage, muscle, synovial fluid; ESP 5 ms, TR 1800 ms).
#    Parameterize the train by its early, central and endpoint angles, with
#    illustrative bounds. Minimize a blur proxy minus the fluid-to-cartilage
#    contrast, with a penalty on the RF-energy proxy. Show the point spread and a phantom image before and after.
#    Then design a segmented 3D protocol whose repetition time, train length
#    and angles transition cubically from the centre to the periphery of
#    k-space, with a soft penalty above a scan-time budget of 300 s.
#
# References
# ----------
#
# .. [1] Busse, R. F., Brau, A. C. S., Vu, A., et al., "Effects of
#    refocusing flip angle modulation and view ordering in 3D fast spin
#    echo", Magnetic Resonance in Medicine 60.3 (2008), pp. 640-649.
#    https://doi.org/10.1002/mrm.21680
#
# .. [2] Buonincontri, G., Paul, D., Liu, W., Forman, C., Kluge, T.,
#    "Doubling the repetition time without paying the price: 3D turbo spin
#    echo with individually parameterized echo trains", Proceedings of the
#    International Society for Magnetic Resonance in Medicine (2025),
#    abstract 566-05-007.
