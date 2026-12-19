# Refocusing trains

```{eval-rst}
.. currentmodule:: blochsim.trains
```

Design refocusing trains from prescribed echo amplitudes. The functions accept and return NumPy arrays, use degrees and milliseconds, and compute in double precision on the CPU without PyTorch.

{func}`prescribed_flips` solves the inverse EPG problem for successive echoes of a CPMG train, optionally including relaxation. {func}`busse_flips` constructs variable-flip-angle refocusing trains for long 3D FSE acquisitions. {func}`effective_te` estimates contrast-equivalent echo times, and {func}`busse_centre_echo` selects a centre echo nearest a target effective TE. Multiple trains can be designed in a single batched call.

The routines also expose derivatives for differentiable train optimization: {func}`prescribed_flips` along changes of the prescribed signal and of
the first angle, {func}`effective_te` along changes of the flip angles, and
{func}`busse_flips` with respect to its three angles.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.trains.prescribed_flips` | Flip angles whose echoes take prescribed amplitudes, and the echoes they give. |
| {obj}`~blochsim.trains.effective_te` | Contrast-equivalent echo time of every echo of a train. |
| {obj}`~blochsim.trains.busse_flips` | Variable flip angles with a prescribed lowest, centre and highest angle. |
| {obj}`~blochsim.trains.busse_centre_echo` | Centre echo whose contrast-equivalent echo time is nearest a target. |
