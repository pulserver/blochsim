# Magnetization

```{eval-rst}
.. currentmodule:: blochsim.magnetization
```

The magnetization state gives custom operators access to the complex EPG configurations. A user-defined operator implements `apply(magnetization, tissue)`, where `tissue` maps public parameter names to broadcast PyTorch tensors. Return a new state of the same shape, dtype and device.

Use a concrete signal model to combine custom operators with the built-in ones. Graphs consisting entirely of native operations are lowered to the existing fused C++ and CUDA engine. A graph containing a custom PyTorch transition executes contiguous native segments on the tissue device, passing the full magnetization state between segments. Native relaxation, RF rotations, exchange, diffusion and flow remain native. Slice-profile integration retains each position until ADC sampling.

Use a finite state count and a fixed repetition count. The current mixed-graph interface does not support sample-only T2-prime dephasing, batched event trains, automatic steady state or device sharding.

For multiple pools or slice positions the additional axes precede the configuration order. The state is scaled by equilibrium magnetization (M0); a semisolid pool carries only longitudinal magnetization.

Operators can also be applied eagerly to an existing state. Supply `T1` and `T2` in ms and any other supported tissue parameters. In eager application, sampling does not collect a signal; the observable transverse magnetization is `state.Fplus[..., 0]`.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.magnetization.EPGMagnetization` | Explicit transverse and longitudinal configuration states. |

See {doc}`operators` for the physical operators and {doc}`model` for defining a signal model.
