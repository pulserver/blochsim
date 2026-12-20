# Parameter estimation

```{eval-rst}
.. currentmodule:: blochsim.estimators
```

Estimators infer tissue parameters from measured voxel signals. Construct an estimator with the signal model, fit it using a simulated training set, then apply it to a volume:

```python
fitter = PERK(acquisition, n_features=1000)
fitter.fit(T1=(200.0, 3000.0), T2=(10.0, 300.0), noise_std=0.01)
maps = fitter.map(volume)
```

`fit(signals=..., parameters=...)` accepts precomputed training arrays instead of simulating a training set from tissue parameters; in this case `map` returns the parameter columns as a tensor. The `rank` or `subspace` argument to `fit` selects a temporal {class}`~blochsim.Subspace`. The fitted basis is available as `subspace`.

`map(volume, execution="auto")` can distribute a large volume over the available CUDA devices. PERK also supports estimated absolute prediction errors (`uncertainty=True`; see {meth}`PERK.uncertainty_of`). For voxel-wise nonlinear least-squares fitting, bartorch's `apps.mobafit` uses the signal model and derivatives supplied by {class}`~blochsim.ModelOperator`.

See {doc}`../explanations/parameter-estimation` for the mathematical methods.

## Methods

| Object | Description |
| --- | --- |
| {obj}`~blochsim.estimators.DictionaryMatcher` | Match signals to dictionary atoms by normalized complex inner product. |
| {obj}`~blochsim.estimators.LookupTable` | Estimate one parameter by interpolation of a monotonic signal feature. |
| {obj}`~blochsim.estimators.PERK` | Parameter estimation via regression with kernels (PERK). |
