# Applications

```{eval-rst}
.. currentmodule:: blochsim
```

## Temporal basis

`Subspace.basis` has shape `(contrasts, rank)`. Use `basis.mT` for BART and bartorch, or `basis.mH.resolve_conj()` for MRI-NUFFT; the transpose and Hermitian transpose differ for complex bases. The parameter estimators can use the same temporal basis.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.Subspace` | Orthonormal temporal basis of a set of signals, for subspace reconstruction. |

## Parameter estimation

All parameter estimators implement {class}`~blochsim.estimators.Estimator`. Construct a concrete estimator with the signal model and training properties, then call it on a volume:

```python
fitter = PERK(model, n_features=1000, T1=(200.0, 3000.0), T2=(10.0, 300.0), noise_std=0.01)
maps = fitter(volume)
```

`fit(signals=..., parameters=...)` accepts precomputed training arrays instead of simulating a training set from tissue parameters; in this case the call returns the parameter columns as a tensor. The `rank` or `subspace` argument to `fit` selects a temporal {class}`~blochsim.Subspace`. The fitted basis is available as `subspace`.

`fitter(volume, execution="auto")` can distribute a large volume over the available CUDA devices. PERK also supports estimated absolute prediction errors (`uncertainty=True`). For voxel-wise nonlinear least-squares fitting, bartorch's `apps.mobafit` uses the signal model and derivatives supplied by {class}`~blochsim.ModelOperator`.

See {doc}`../explanations/parameter-estimation` for the mathematical methods.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.estimators.Estimator` | Shared fitting and estimation interface. |
| {obj}`~blochsim.estimators.DictionaryMatcher` | Match signals to dictionary atoms by normalized complex inner product. |
| {obj}`~blochsim.estimators.LookupTable` | Estimate one parameter by interpolation of a monotonic signal feature. |
| {obj}`~blochsim.estimators.PERK` | Parameter estimation via regression with kernels (PERK). |

## Sequence optimization

Optimize a differentiable objective with respect to sequence parameters; see
{doc}`../explanations/sequence-design`.

{class}`~blochsim.optim.SequenceDesign` specifies the objective and variables. {class}`~blochsim.optim.Bounded` parameterizes a variable within an interval. {func}`~blochsim.optim.crlb` computes the Cramér–Rao variance bounds from a signal Jacobian and noise model.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.optim.Bounded` | Initial value and lower and upper bounds of an optimization variable. |
| {obj}`~blochsim.optim.SequenceDesign` | Minimize a differentiable objective over acquisition parameters. |
| {obj}`~blochsim.optim.crlb` | Cramér–Rao lower bound on the variance of each parameter. |

### Refocusing trains

Design refocusing trains from prescribed echo amplitudes. The functions accept and return NumPy arrays, use degrees and milliseconds, and compute in double precision on the CPU without PyTorch.

{func}`~blochsim.trains.prescribed_flips` solves the inverse EPG problem for successive echoes of a CPMG train, optionally including relaxation. {func}`~blochsim.trains.variable_refocusing_flips` constructs variable-flip-angle refocusing trains for long 3D FSE acquisitions. {func}`~blochsim.trains.effective_te` estimates contrast-equivalent echo times, and {func}`~blochsim.trains.centre_echo_for_te` selects a centre echo nearest a target effective TE. Multiple trains can be designed in a single batched call.

The routines also expose derivatives for train optimization: {func}`~blochsim.trains.prescribed_flips` with respect to the target echo amplitudes and first flip angle, {func}`~blochsim.trains.effective_te` with respect to the refocusing angles, and {func}`~blochsim.trains.variable_refocusing_flips` with respect to its three control angles.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.trains.prescribed_flips` | Refocusing angles and resulting echo amplitudes for a prescribed signal. |
| {obj}`~blochsim.trains.effective_te` | Contrast-equivalent echo time of every echo of a train. |
| {obj}`~blochsim.trains.variable_refocusing_flips` | Variable flip angles with a prescribed lowest, centre and highest angle. |
| {obj}`~blochsim.trains.centre_echo_for_te` | Centre echo whose contrast-equivalent echo time is nearest a target. |

## Model operator

{class}`ModelOperator` maps parameter arrays `(..., channels)` to contrast images `(..., contrasts)` and supplies Jacobian-vector and adjoint products. It supports a complex amplitude and box bounds on the physical parameters. bartorch's `nlop.SignalModel` adapts an existing BlochSim model operator to a nonlinear BART operator; `nlop.BlochSignalModel` provides a convenience constructor. {meth}`ModelOperator.physics` wraps the model for deepinv. See {doc}`../explanations/model-based-reconstruction`.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.ModelOperator` | Evaluate a signal model over parameter maps and provide Jacobian products. |


## Readout modulation

| Object | Description |
| --- | --- |
| {obj}`~blochsim.ReadoutModulation` | Compress transverse evolution during ADC samples. |

## ADC samples

| Object | Description |
| --- | --- |
| {obj}`~blochsim.SimulationResult` | Raw sampled signals, timestamps and acquisition indices from an EPG model. |
