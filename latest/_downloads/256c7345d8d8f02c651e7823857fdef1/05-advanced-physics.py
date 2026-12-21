"""
===================
5. Advanced physics
===================

MR contrast depends on more than T1 and T2. In this lesson, we use an
inversion-prepared fingerprinting acquisition to examine transmit-field
variation, slice profiles, exchange, magnetization transfer, off-resonance,
inversion efficiency, diffusion and flow.

**Learning objectives**

- Include supported physical effects by supplying the corresponding tissue parameters.
- Model a transmit array and RF shim.
- Evaluate a sampled RF pulse at multiple positions through a slice.
- Include exchanging free-water and semisolid pools.
- Identify when a tissue parameter leaves the signal unchanged.

Previous: :doc:`04-closed-form-signal-model`. Next:
:doc:`06-description-based-simulation`, where events are imported from
a Pulseq file or a scanner sequence description.
"""

# %%
# .. colab-link::
#    :needs_gpu: 0
#
#    !pip install blochsim matplotlib
#    !wget --quiet --no-clobber https://raw.githubusercontent.com/pulserver/blochsim/main/docs/figure_style.py

# sphinx_gallery_start_ignore
import warnings
from pathlib import Path

import matplotlib.pyplot as plt

from figure_style import MUTED, PAGE_WIDTH, SERIES, legend_outside

warnings.filterwarnings("ignore")
# The gallery runs an example from its own directory; a shell may not.
DATA = Path("data") if Path("data").is_dir() else Path(__file__).parent / "data"
# sphinx_gallery_end_ignore

# %%
# Sequence
# --------
#
# The test sequence is an inversion-prepared fingerprinting train: 400
# repetitions at TR = 10 ms, with a flip angle that rises from 5 to 55 degrees
# and falls back. The changing flip angles reveal several physical effects on the signal.
# For mechanisms that depend on the steady-state family, we change the
# readout handler.
import numpy as np
import torch

from blochsim.models import MRFModel

FLIP_DEG = np.concatenate((np.linspace(5.0, 55.0, 200), np.linspace(55.0, 5.0, 200)))
fingerprinting = MRFModel(flip=FLIP_DEG, TR=10.0, TI=20.0, states=20)
WATER = dict(T1=1000.0, T2=80.0)
baseline = fingerprinting(**WATER)

# %%
# Inspect the tissue properties explicitly declared by the signal model:
print(f"declared: {', '.join(fingerprinting.properties)}")

# %%
# Event-based simulators recognize additional standard tissue properties
# beyond those they explicitly expose. The list below contains the names the
# framework recognizes, not a promise that every property changes the signal
# of every sequence. Closed-form-only simulators reject undeclared tissue
# properties. Hybrid models may support additional properties only when
# their event-based layout is evaluated.
print("Additional EPG tissue fields are documented on EPGModel.__call__.")

# %%
# Transmit field
# --------------
#
# ``B1`` is the ratio of actual to nominal transmit amplitude. In this
# variable-flip-angle train, a transmit error changes the signal evolution,
# not merely its scale. A sufficiently informative acquisition may estimate B1
# alongside T1 and T2; ignoring transmit variation can bias their estimates.
transmit = torch.tensor([0.7, 0.85, 1.0, 1.15])
scaled = fingerprinting(**WATER, B1=transmit)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.42 * PAGE_WIDTH))
for row, value in enumerate(transmit):
    ax.plot(abs(scaled[row]), color=SERIES[row], label=f"B1 = {float(value):.2f}")
ax.set(xlabel="repetition", ylabel="|signal| (a.u.)", xlim=(0, 400), ylim=(0, None))
legend_outside(ax)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Transmit array and RF shim
# --------------------------
#
# With parallel transmission, the effective RF field in a voxel is the
# complex sum of the individual transmit fields. Supply the channel-wise
# magnitude and phase as ``B1`` and ``B1phase``. A
# complex array passed as ``shim`` to an RF operator specifies the drive
# weights of the transmit channels.
#
# Take four channels whose sensitivities are a quarter turn apart in phase.
# Equal complex drive weights cancel these four fields. Applying an opposite
# phase offset to each channel makes the fields add coherently. The tissue
# property ``B1phase`` and shim phases are in radians.
import math

from dataclasses import replace

from blochsim.models import FSEModel
from blochsim.operators import Excitation, CrushedRefocusing, SampledRFPulse
from blochsim.magnetization import EPGMagnetization

CHANNELS, VOXELS = 4, 3
sensitivity = torch.full((CHANNELS, VOXELS), 1.0 / CHANNELS)
sensitivity_phase = (
    (torch.arange(CHANNELS)[:, None] * 2.0 * math.pi / CHANNELS)
    .expand(CHANNELS, VOXELS)
    .contiguous()
    .float()
)
ARRAY = dict(
    T1=torch.linspace(600.0, 1400.0, VOXELS),
    T2=torch.linspace(40.0, 120.0, VOXELS),
    B1=sensitivity,
    B1phase=sensitivity_phase,
)


def first_echo(step_rad):
    """First echo of a train driven with a given phase step between channels."""
    shim = torch.exp(-1j * step_rad * torch.arange(CHANNELS))

    class ShimmedExcitation(Excitation):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, shim=shim, **kwargs)

    class ShimmedRefocusing(CrushedRefocusing):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, shim=shim, **kwargs)

    class ShimmedFSE(FSEModel):
        handlers = replace(
            FSEModel.handlers,
            excitation=ShimmedExcitation,
            refocusing=ShimmedRefocusing,
        )

    train = ShimmedFSE(ESP=5.0, flip=torch.full((8,), 150.0), states=12)
    return train(**ARRAY)[..., 0].abs()


steps_rad = torch.linspace(0.0, 2.0 * math.pi, 61)
swept = torch.stack([first_echo(float(step)) for step in steps_rad])

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.42 * PAGE_WIDTH))
degrees = torch.rad2deg(steps_rad).numpy()
for voxel in range(VOXELS):
    ax.plot(
        degrees,
        swept[:, voxel].numpy(),
        color=SERIES[voxel],
        label=f"voxel {voxel + 1}",
    )
for marked, text in ((0.0, "driven alike"), (360.0 / CHANNELS, "counter-rotated")):
    ax.axvline(marked, color=MUTED, linestyle=":", linewidth=1.4)
    ax.annotate(text, xy=(marked + 4.0, 0.03), color=MUTED, rotation=90, va="bottom")
ax.set(
    xlabel="phase step between channels (deg)",
    ylabel="first echo (a.u.)",
    xlim=(0.0, 360.0),
    xticks=[0, 90, 180, 270, 360],
)
legend_outside(ax)
plt.show()
print(f"driven alike     {[round(float(v), 4) for v in first_echo(0.0)]}")
print(
    "counter-rotated  "
    f"{[round(float(v), 4) for v in first_echo(2.0 * math.pi / CHANNELS)]}"
)
# sphinx_gallery_end_ignore

# %%
# Each RF event can specify its own shim, so excitation and refocusing
# pulses need not use the same transmit weights.
#
# Shaped RF pulse and slice profile
# ---------------------------------
#
# The RF pulses used so far are instantaneous. For a finite slice-selective
# pulse, numerical integration of the Bloch equations accounts for the
# spatially varying RF response and off-resonance during excitation.
#
# BlochSim accepts sampled complex RF waveforms, including RF definitions
# imported from Pulseq or MRD descriptions. This example uses a 2 ms
# slice-selective 90-degree SLR pulse designed for a 5 mm slice:
waveform = np.load(DATA / "slr90.npz")
rf = dict(
    waveform=waveform["samples"],
    dwell_s=float(waveform["dwell_s"]),
    bandwidth_hz=float(waveform["bandwidth_hz"]),
)


class ShapedExcitation(Excitation):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **rf, **kwargs)


class ShapedRefocusing(CrushedRefocusing):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **rf, **kwargs)


class ShapedFSE(FSEModel):
    handlers = replace(
        FSEModel.handlers, excitation=ShapedExcitation, refocusing=ShapedRefocusing
    )


# %%
# Each RF operator specifies its envelope and can request spatial sampling.
# The engine uses one shared grid for the magnetization through the slice.
PROTOCOL = dict(ESP=5.0, TR=3000.0, T1=830.0, T2=80.0, states=48)
angles = torch.full((48,), 150.0)

hard = FSEModel(**PROTOCOL)(flip=angles)
centre = ShapedFSE(**PROTOCOL)(flip=angles)


class IntegratedExcitation(ShapedExcitation):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, slice_samples=21, **kwargs)


class IntegratedFSE(ShapedFSE):
    handlers = replace(ShapedFSE.handlers, excitation=IntegratedExcitation)


across = IntegratedFSE(**PROTOCOL)(flip=angles)

# sphinx_gallery_start_ignore
positions = torch.linspace(-1.0, 1.0, 121, dtype=torch.float64)
samples = torch.as_tensor(waveform["samples"], dtype=torch.complex128)
dwell_s = float(waveform["dwell_s"])
drive = 0.5 * math.pi * samples / samples.sum()  # 90 degrees on resonance
offset_hz = positions * float(waveform["bandwidth_hz"])
state = EPGMagnetization(m0=torch.ones_like(positions), states=1)
rotated = SampledRFPulse(drive / dwell_s, dwell_s=dwell_s)(
    state, dict(T1=float("inf"), T2=float("inf"), B0=offset_hz)
)
turned_deg = torch.rad2deg(torch.acos(rotated.Z[..., 0].real.clamp(-1.0, 1.0)))

fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 0.38 * PAGE_WIDTH))
time_ms = 1e3 * np.arange(waveform["samples"].size) * float(waveform["dwell_s"])
axes[0].plot(
    time_ms,
    np.abs(waveform["samples"]) / np.abs(waveform["samples"]).max(),
    color=SERIES[0],
)
axes[0].set(xlabel="time (ms)", ylabel="envelope (a.u.)", title="pulse")
axes[1].plot(positions.numpy(), turned_deg.numpy(), color=SERIES[0])
axes[1].axhline(90.0, color=MUTED, linestyle=":")
axes[1].set(
    xlabel="position (slice thicknesses)",
    ylabel="flip turned (deg)",
    title="flip across the slice",
)
plt.show()
print(f"at the slice centre     {float(hard.abs().max()):.4f} (hard pulse)")
print(f"the shaped pulse there  {float(centre.abs().max()):.4f}")
print(f"averaged over the slice {float(across.abs().max()):.4f}")
print(
    "the profile costs       "
    f"{100 * (1 - float(across.abs().max()) / float(hard.abs().max())):.0f}% "
    "of the signal"
)
# sphinx_gallery_end_ignore

# %%
# The RF pulse produces a nearly uniform flip across its passband and a
# smaller flip outside. For this waveform, the centre-of-slice signal is
# close to the ideal-pulse result, whereas the slice-integrated signal is
# substantially smaller. In a refocused train, spatially varying refocusing
# angles also alter the relative contributions of the echo pathways. The
# slice profile therefore changes both amplitude and temporal evolution.
#
# Exchange and magnetization transfer
# -----------------------------------
#
# A second *free* pool, such as myelin water next to intra- and extracellular
# water, is recorded along with the first. A *bound* pool has a T2 of tens of
# microseconds, is never recorded, and exchanges magnetization with the water
# that is.
#
# Five properties describe an exchanging free pool and three a bound pool. The
# values below are the white matter model of Malik et al. (Magn. Reson. Med.
# 2018), on a spoiled gradient echo train driven to steady state. Changing the
# readout handler changes the dephasing assumption of the model.


REPETITIONS, SPOILING_STEP = 200, 117.0
index = np.arange(REPETITIONS)
WHITE_MATTER = dict(T1=779.0, T2=45.0)
FREE = dict(poolB_exchange=2.0, poolB_T1=500.0, poolB_T2=20.0)
BOUND = dict(bound_exchange=4.3, bound_T1=779.0)


from dataclasses import replace

from blochsim.operators import Refocusing, SampleThenSpoil, SampleThenWait


class SpoiledMRF(MRFModel):
    handlers = replace(MRFModel.handlers, readout=SampleThenSpoil)


spoiled = SpoiledMRF(
    flip=np.full(REPETITIONS, 10.0),
    phases=SPOILING_STEP * index * (index + 1) / 2.0,
    TR=5.0,
    TI=0.0,
    states=40,
)
one_pool = spoiled(**WHITE_MATTER)
with_free = spoiled(**WHITE_MATTER, poolB_fraction=0.2, **FREE)
with_bound = spoiled(**WHITE_MATTER, bound_fraction=0.117, **BOUND)

# %%
# A pool fraction is a tissue property, so sweeping it is one call over many
# voxels. At a fraction of zero both must return the one-pool signal:
fractions = torch.linspace(0.0, 0.3, 31)
free_sweep = spoiled(**WHITE_MATTER, poolB_fraction=fractions, **FREE)
bound_sweep = spoiled(**WHITE_MATTER, bound_fraction=fractions, **BOUND)

# sphinx_gallery_start_ignore
fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 0.4 * PAGE_WIDTH))
for color, label, values in (
    (MUTED, "one pool", one_pool),
    (SERIES[1], "second free pool", with_free),
    (SERIES[2], "bound pool", with_bound),
):
    axes[0].plot(abs(np.asarray(values).reshape(-1)), color=color, label=label)
axes[0].set(
    xlabel="repetition",
    ylabel="|signal| (a.u.)",
    title="approach to steady state",
    xlim=(0, REPETITIONS),
)
settled = float(abs(np.asarray(one_pool).reshape(-1)[-1]))
axes[1].axhline(settled, color=MUTED)
axes[1].plot(fractions.numpy(), abs(free_sweep[:, -1]), color=SERIES[1])
axes[1].plot(fractions.numpy(), abs(bound_sweep[:, -1]), color=SERIES[2])
axes[1].set(
    xlabel="second-pool fraction",
    ylabel="steady-state |signal| (a.u.)",
    title="effect of the fraction",
)
legend_outside(fig)
plt.show()
print(f"one pool settles at   {settled:.5f}")
print(f"a second free pool    {float(abs(np.asarray(with_free).reshape(-1)[-1])):.5f}")
print(f"a bound pool          {float(abs(np.asarray(with_bound).reshape(-1)[-1])):.5f}")
print(
    "at a fraction of zero the two rejoin it, to "
    f"{float(max(abs(free_sweep[0, -1] - settled), abs(bound_sweep[0, -1] - settled))):.1e}"
)
# sphinx_gallery_end_ignore

# %%
# With these chosen parameters, the secondary free pool increases the
# measured signal and the semisolid pool decreases it. Both changes depend
# on the pool fractions, relaxation rates, exchange rates and RF irradiation.
# The free pools contribute directly to the signal; the semisolid pool affects
# observable magnetization through exchange and saturation.
#
# Both free-pool exchange and semisolid magnetization transfer can be
# included in the same model evaluation:
three_pool = spoiled(
    **WHITE_MATTER, poolB_fraction=0.2, **FREE, bound_fraction=0.117, **BOUND
)

# sphinx_gallery_start_ignore
print(f"both pools together   {float(abs(np.asarray(three_pool).reshape(-1)[-1])):.5f}")
# sphinx_gallery_end_ignore

# %%
# Off resonance
# -------------
#
# ``B0`` is the off-resonance frequency in Hz; it causes coherent phase
# accumulation between events. For this ideal unbalanced train the sampled
# magnitude is nearly insensitive to off-resonance, whereas the balanced
# train develops a periodic frequency response. This difference is specific
# to the readout and timing assumptions, not a general absence of B0 effects
# in unbalanced acquisitions.


class BalancedMRF(MRFModel):
    handlers = replace(MRFModel.handlers, refocusing=Refocusing, readout=SampleThenWait)


offsets_hz = torch.linspace(-150.0, 150.0, 121)
banded = BalancedMRF(flip=np.full(64, 20.0), TR=10.0, TI=0.0, states=20)(
    T1=1000.0, T2=80.0, B0=offsets_hz, repetitions="auto"
)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
ax.plot(offsets_hz, abs(banded[:, -1]), color=SERIES[0])
for band in (-100.0, 0.0, 100.0):
    ax.axvline(band, color=MUTED, linestyle=":", linewidth=1.2)
ax.set(xlabel="off resonance (Hz)", ylabel="|signal| (a.u.)", xlim=(-150, 150))
plt.show()
# sphinx_gallery_end_ignore

# %%
# The signal repeats every 1 / TR = 100 Hz, with the dotted lines at the band
# centres.
#
# Inversion efficiency
# --------------------
#
# For ideal inversion, ``inv_efficiency`` scales the reversed longitudinal
# magnetization (unity is perfect inversion). The effect on contrast is
# strongest near the beginning of this inversion-prepared train and diminishes
# as the preceding inversion becomes less influential.
efficiencies = torch.tensor([1.0, 0.9, 0.8])
inverted = fingerprinting(**WATER, inv_efficiency=efficiencies)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(0.8 * PAGE_WIDTH, 0.4 * PAGE_WIDTH))
for row, value in enumerate(efficiencies):
    ax.plot(
        abs(inverted[row][:80]),
        color=SERIES[row],
        label=f"efficiency {float(value):.1f}",
    )
ax.set(xlabel="repetition", ylabel="|signal| (a.u.)", xlim=(0, 80))
legend_outside(ax)
plt.show()
first = float(inverted[2][0].abs() / inverted[0][0].abs())
last = float((inverted[2][-1] - inverted[0][-1]).abs() / inverted[0][-1].abs())
print(f"the first repetition falls to {first:.3f} of the ideal;")
print(f"by the four-hundredth the three agree to {last:.1e}")
# sphinx_gallery_end_ignore

# %%
# Diffusion and flow
# ------------------
#
# The EPG diffusion and coherent flow terms require the physical gradient
# moment represented by a unit order shift. Set ``dephasing_rad`` on the
# shifting operator to the phase difference across a voxel and supply
# ``voxel_size_m`` to the model as the corresponding voxel length. The ratio determines spatial wavenumber. Without this gradient
# scale, the diffusion and gradient-induced flow phase terms are inactive;
# flow washout can still occur if a voxel length is specified. Specify ``D``
# in µm²/ms and velocity ``v`` in m/s.
from blochsim.operators import SampleThenShift


class DephasingReadout(SampleThenShift):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, dephasing_rad=4.0 * math.pi, **kwargs)


class MovingMRF(MRFModel):
    handlers = replace(MRFModel.handlers, readout=DephasingReadout)


moving = MovingMRF(
    flip=FLIP_DEG,
    TR=10.0,
    TI=20.0,
    states=20,
    voxel_size_m=1e-3,
)
diffusivities = torch.tensor([0.0, 1.0, 2.0, 3.0])
velocities = torch.tensor([0.0, 0.01, 0.03, 0.05])
diffusing = moving(**WATER, D=diffusivities)
flowing = moving(**WATER, v=velocities)

# %%
# Diffusion causes relatively small changes for this gradient schedule.
# The plot shows the difference from the zero-diffusion signal, normalized
# by its peak amplitude. Flow produces a larger change for these parameters.

# sphinx_gallery_start_ignore
fig, axes = plt.subplots(
    2, 1, figsize=(0.8 * PAGE_WIDTH, 0.75 * PAGE_WIDTH), sharex=True
)
undiffused = diffusing[0].abs()
for row in range(1, len(diffusivities)):
    change_pct = 100 * (diffusing[row].abs() - undiffused) / undiffused.max()
    axes[0].plot(
        change_pct.numpy(),
        color=SERIES[row - 1],
        label=f"D = {float(diffusivities[row]):.0f} µm²/ms",
    )
axes[0].axhline(0.0, color=MUTED, lw=1.2)
axes[0].set(ylabel="change from D = 0 (%)", title="diffusion")
for row in range(len(velocities)):
    axes[1].plot(
        abs(flowing[row]),
        color=SERIES[row],
        label=f"v = {100 * float(velocities[row]):.0f} cm/s",
    )
axes[1].set(xlabel="repetition", ylabel="|signal| (a.u.)", title="flow")
for axis in axes:
    legend_outside(axis)
plt.show()
change = float((diffusing[3] - diffusing[0]).abs().max() / diffusing[0].abs().max())
flow_change = float((flowing[3] - flowing[0]).abs().max() / flowing[0].abs().max())
print(f"D = 3 departs from D = 0 by {change:.0%}")
print(f"5 cm/s departs by {flow_change:.1f}x the unflowed signal")
# sphinx_gallery_end_ignore

# %%
# Diffusion attenuates coherence pathways with nonzero spatial wavenumber.
# Flow changes the phase of those pathways and replaces some of the
# magnetization in the voxel with inflowing spins.
#
# Unused properties
# -----------------
#
# Neutral values recover the baseline physics: unit transmit scaling, zero
# off-resonance and empty additional pools. In the example below, setting
# these parameters explicitly produces the same result as leaving them out.
# The dispatcher can avoid unnecessary computation for inactive physics when
# the path permits it.
idle = fingerprinting(
    **WATER,
    B0=0.0,
    D=0.0,
    v=0.0,
    poolB_fraction=0.0,
    bound_fraction=0.0,
    inv_efficiency=1.0,
)
print(
    f"largest difference: {np.abs(np.asarray(idle) - np.asarray(baseline)).max():.1e}"
)

# %%
# The kernels already support up to four additional exchanging free pools and
# one semisolid pool. Physics beyond the implemented model, such as arbitrary
# per-event gradient moments instead of integer EPG shifts, requires changes
# to the event representation and kernels rather than an extra tissue keyword.
#
# Exercise
# --------
#
# Use the fingerprinting train above to explore the effect of each tissue
# property individually. Compare B1 scaling and transmit shimming, finite
# RF waveforms and slice integration, free-water exchange and magnetization
# transfer, off-resonance, inversion efficiency, diffusion and flow.
# When appropriate, check that the neutral parameter value recovers the
# baseline signal.
