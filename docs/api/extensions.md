# Custom extensions

```{eval-rst}
.. currentmodule:: blochsim
```

Define a new EPG model by subclassing `EPGModel`, declaring the handlers and implementing its layout.

## Handlers

Declare handlers on the concrete model class. To change one slot in an existing model, subclass it and set `handlers = dataclasses.replace(BaseModel.handlers, readout=MyOperator)`. Each handler is an operator class (see the operator catalogue below); operators can be composed using `@`.

| Attribute | Event | Default |
| --- | --- | --- |
| `excitation` | RF, use *excitation* | `Excitation` |
| `refocusing` | RF, use *refocusing* | `Refocusing` |
| `inversion` | RF, use *inversion* | `IdealInversion` |
| `saturation` | RF, use *saturation* | `OffResonancePulse` |
| `preparation` | RF, use *preparation* | Preserve event |
| `other` | RF, use *other* | Preserve event |
| `unknown` | RF, use unspecified | Preserve event |
| `readout` | ADC, with the gradients after it | `Sample` |
| `wait` | Pulseq block without RF or ADC; synthetic wait | `Wait` |

For imports, handlers receive the RF, ADC or wait metadata documented by {class}`~blochsim.EventHandlers`. Models with per-event or protocol-dependent gradient actions require a concrete subclass with an explicit handler mapping for importing a reduced description. Synthetic SPGR trains and stimulated-echo layouts pass the event-specific `action` keyword to their readout handler. Every Pulseq block without RF or ADC supplies its duration to the wait handler. The default free evolution is implicit in the event timestamps. Custom wait handlers require block durations, which reduced MRD descriptions may lack. Finite RF waveforms are defined by the protocol; conflicting RF handler overrides are rejected rather than ignored.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.EventHandlers` | Map event roles to operator classes. |

## Physical operators

Operators are timed physical operations. Compose consecutive operators with `@` or use `Operator(...)` to specify time offsets. {class}`~blochsim.operators.SampledRFPulse` represents a waveform as hard-pulse rotations at each sample with intervening free evolution, including supported relaxation, precession and exchange.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.operators.Operator` | Base class for a timed physical operation. |
| {obj}`~blochsim.operators.Excitation` | Excitation pulse. |
| {obj}`~blochsim.operators.CrushedRefocusing` | Refocusing pulse between two idealized crusher shifts. |
| {obj}`~blochsim.operators.Refocusing` | Refocusing pulse without crushers. |
| {obj}`~blochsim.operators.IdealInversion` | Ideal inversion pulse. |
| {obj}`~blochsim.operators.OffResonancePulse` | Off-resonance saturation pulse that deposits power in a semisolid pool. |
| {obj}`~blochsim.operators.SampledRFPulse` | Shaped RF waveform approximated by a hard rotation and free-evolution interval per sample. |
| {obj}`~blochsim.operators.Sample` | One ADC sample of the transverse magnetization. |
| {obj}`~blochsim.operators.Wait` | Free evolution with an optional EPG gradient action. |
| {obj}`~blochsim.operators.ShiftOrder` | Instantaneous EPG configuration-order shift. |
| {obj}`~blochsim.operators.SpoilTransverse` | Ideal transverse spoiling of zero duration. |
| {obj}`~blochsim.operators.SampleThenWait` | Sample, then free evolution. |
| {obj}`~blochsim.operators.SampleThenShift` | Sample, shift coherence orders, then wait. |
| {obj}`~blochsim.operators.ShiftThenSample` | Shift coherence orders, sample, then wait. |
| {obj}`~blochsim.operators.SampleThenSpoil` | Sample, apply ideal transverse spoiling, then wait. |
| {obj}`~blochsim.operators.SampleEchoCenter` | Sample marked as the echo centre, then wait. |


To implement an operation directly on a PyTorch magnetization state, subclass `Operator` and define `__call__`. See Magnetization state below.

## Magnetization state

The magnetization state gives custom operators access to the complex EPG configurations. A user-defined operator implements `apply(magnetization, tissue)`, where `tissue` maps public parameter names to broadcast PyTorch tensors. Return a new state of the same shape, dtype and device.

Use a concrete signal model to combine custom operators with the built-in ones. Graphs consisting entirely of native operations are lowered to the existing fused C++ and CUDA engine. A graph containing a custom PyTorch transition executes contiguous native segments on the tissue device, passing the full magnetization state between segments. Native relaxation, RF rotations, exchange, diffusion and flow remain native. Slice-profile integration retains each position until ADC sampling.

Use a finite state count and a fixed repetition count. The current mixed-graph interface does not support sample-only T2-prime dephasing, batched event trains, automatic steady state or device sharding.

For multiple pools or slice positions the additional axes precede the configuration order. The state is scaled by equilibrium magnetization (M0); a semisolid pool carries only longitudinal magnetization.

Operators can also be applied eagerly to an existing state. Supply `T1` and `T2` in ms and any other supported tissue parameters. In eager application, sampling does not collect a signal; the observable transverse magnetization is `state.Fplus[..., 0]`.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.magnetization.EPGMagnetization` | Explicit transverse and longitudinal configuration states. |

See {doc}`model` for defining a signal model.

## RF waveform resources

| Object | Description |
| --- | --- |
| {obj}`~blochsim.pulses.RFWaveform` | Sampled RF envelope. |
| {obj}`~blochsim.pulses.ShimDefinition` | Static parallel-transmit weights. |
| {obj}`~blochsim.pulses.SpinorRotation` | Differentiable RF rotation. |
| {obj}`~blochsim.pulses.SliceProfile` | Slice positions and interpolation settings. |
| {obj}`~blochsim.operators.AdcRole` | ADC role. |
| {obj}`~blochsim.operators.RfUse` | RF use. |
| {obj}`~blochsim.operators.EventAction` | EPG gradient and spoiling actions. |
