# Refocusing trains

```{eval-rst}
.. currentmodule:: blochsim.trains
```

Design refocusing trains from prescribed echo amplitudes. The functions accept and return NumPy arrays, use degrees and milliseconds, and compute in double precision on the CPU without PyTorch.

{func}`prescribed_flips` solves the inverse EPG problem for successive echoes of a CPMG train, optionally including relaxation. {func}`busse_flips` constructs variable-flip-angle refocusing trains for long 3D FSE acquisitions. {func}`effective_te` estimates contrast-equivalent echo times, and {func}`busse_centre_echo` selects a centre echo nearest a target effective TE. Multiple trains can be designed in a single batched call.

The routines also expose derivatives for train optimization: {func}`prescribed_flips` with respect to the target echo amplitudes and first flip angle, {func}`effective_te` with respect to the refocusing angles, and {func}`busse_flips` with respect to its three control angles.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.trains.prescribed_flips` | Refocusing angles and resulting echo amplitudes for a prescribed signal. |
| {obj}`~blochsim.trains.effective_te` | Contrast-equivalent echo time of every echo of a train. |
| {obj}`~blochsim.trains.busse_flips` | Variable flip angles with a prescribed lowest, centre and highest angle. |
| {obj}`~blochsim.trains.busse_centre_echo` | Centre echo whose contrast-equivalent echo time is nearest a target. |
