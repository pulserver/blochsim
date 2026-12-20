# Operators

```{eval-rst}
.. currentmodule:: blochsim.operators
```

Operators are timed physical operations. Compose consecutive operators with `@` or use `SequenceOperator` to specify time offsets. {class}`SampledRFPulse` represents a waveform as hard-pulse rotations at each sample with intervening free evolution, including supported relaxation, precession and exchange.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.operators.Operator` | Base class for a timed physical operation. |
| {obj}`~blochsim.operators.SequenceOperator` | Group operators in time. |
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


To implement an operation directly on a PyTorch magnetization state, subclass `Operator` and define `apply`. See {doc}`magnetization` for the state and execution contract.
