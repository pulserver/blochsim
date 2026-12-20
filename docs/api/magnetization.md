# Magnetization

```{eval-rst}
.. currentmodule:: blochsim.magnetization
```

The magnetization state gives custom operators access to the complex EPG configurations. A user-defined operator implements `apply(magnetization, tissue)`, where `tissue` maps public parameter names to broadcast PyTorch tensors. Return a new state of the same shape, dtype and device.

Use a concrete signal model to combine custom operators with the built-in ones. Graphs consisting entirely of native operations are lowered to the existing fused C++ and CUDA engine. A graph containing a custom PyTorch transition executes on the tissue device using differentiable single-pool EPG transitions. This path supports ideal nonselective RF, relaxation and off-resonance precession, configuration-order shifts, transverse spoiling, and sampling. Specify a finite state count and a fixed repetition count. Shaped/selective RF, parallel transmit, exchange, diffusion, flow, intravoxel field spread, slice integration, automatic steady state and device sharding are not implemented for mixed graphs. Unsupported settings are rejected.

Operators can also be applied eagerly to an existing state. Supply `T1` and `T2` in ms and any other supported tissue parameters. In eager application, sampling does not collect a signal; the observable transverse magnetization is `state.Fplus[..., 0]`.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.magnetization.EPGMagnetization` | Explicit transverse and longitudinal configuration states. |

See {doc}`operators` for the physical operators and {doc}`model` for defining a signal model.
