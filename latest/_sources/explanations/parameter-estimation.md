# Parameter estimation

```{admonition} TL;DR
:class: tldr

- Parameter estimation fits a tissue model to measured MR signals.
- Dictionary matching, lookup tables, PERK and nonlinear least squares have different computational and statistical properties.
- Unmodelled variation in properties such as the transmit field can bias the estimated tissue parameters.
```

An estimator takes a signal model and assumptions about the unknown tissue properties. From images or reconstructed temporal coefficients, it estimates those properties independently at each voxel.

## The inverse problem

Given a measured voxel signal $y$ and a model $s(\theta)$ with parameters $\theta$, the inverse problem is to infer those parameters. BlochSim offers several estimation strategies:

- **Dictionary matching** simulates a grid of parameter combinations and selects the atom with greatest normalized correlation magnitude with the measurement. The estimated scale is recovered from the match; parameter estimates are restricted to the grid.
- **Lookup tables** invert a simulated monotonic scalar feature by interpolation, for example an MP2RAGE ratio at a specified transmit field.
- **PERK** (parameter estimation via regression with kernels) fits a regression using simulations drawn from a prior over the tissue parameters. It can also estimate the magnitude of its prediction error.
- **Nonlinear least squares** minimizes the signal residual with respect to continuous parameters, typically iteratively using the Jacobian ({doc}`derivatives`). BlochSim supplies the model and its derivatives for such fits.

Dictionary size increases as the product of the number of grid points along every parameter axis. Lookup tables avoid a multidimensional search when the other properties are known. The cost of nonlinear fitting depends on the number of model and derivative evaluations, while PERK depends on the training distribution and feature dimension.

## Matching two echoes

For illustration, take two candidate two-echo evolutions normalized to their first sample, $d_1=(1,0.5)$ and $d_2=(1,1)$. The first corresponds to $e^{-\mathrm{ESP}/T_2}=0.5$ for ideal spin echoes, and the second to the limit of very long $T_2$.

The measurement is $y = (0.9, 0.6)$. Matching normalizes the atoms and the
measurement and compares them by inner product:

$$
\hat d_1 = (0.894, 0.447), \quad \hat d_2 = (0.707, 0.707), \quad \hat y = (0.832, 0.555),
$$

giving the scores $\hat y \cdot \hat d_1 = 0.992$ and $\hat y \cdot \hat d_2 = 0.980$. Dictionary matching selects the $T_2$ represented by $d_1$. The least-squares scale factor $a$ for this atom is:

$$
\hat a = \frac{\lVert y \rVert \, (\hat y \cdot \hat d_1)}{\lVert d_1 \rVert} = \frac{1.082 \times 0.992}{1.118} = 0.96,
$$

Here $\lVert\cdot\rVert$ is the Euclidean norm. Because the example atoms were normalized to their first sample, $\hat a$ estimates the first-echo amplitude rather than equilibrium magnetization itself. For the physical dictionary with its full simulated amplitude, the corresponding scale factor estimates $M_0$ (assuming an appropriate receive-sensitivity convention).

To model imperfect refocusing, generate the FSE dictionary jointly over $T_2$ and $B_1$. This incorporates the stimulated echo pathways associated with the effective flip angle.

## Estimation in code

```python
from blochsim.estimators import DictionaryMatcher

fse = FSEModel(flip=[180.0] * 8, ESP=10.0, TR=3000.0)
T2, B1 = torch.meshgrid(
    torch.linspace(20.0, 200.0, 91), torch.linspace(0.5, 1.2, 15), indexing="ij"
)
matcher = DictionaryMatcher(fse).fit(T2=T2.flatten(), B1=B1.flatten(), T1=830.0, M0=1.0)
matcher(fse(T1=830.0, T2=80.0, B1=0.7))
```

```text
{'T2': tensor(80.), 'B1': tensor(0.7000), 'T1': tensor(830.), 'M0': tensor(1.0000)}
```

- `fit` simulates the dictionary: one entry per grid point, $T_2$ and $B_1$
  sampled jointly, $T_1$ held fixed.
- Calling the matcher on measured echoes returns the grid point of highest
  normalized correlation, and the scale $M_0$.
- In this noise-free, in-model example, the grid includes the true $B_1$ and $T_2$, and the matcher recovers both.

## Estimator properties

```{figure} /generated/figures/parameter_estimation.png
:width: 100%
:alt: Relative T2 error across the T2 range for five estimators, and median error against mapping time per voxel.

T2 and M0 from a 16-echo spin echo at 1 % noise. The lookup table uses the ratio of late to early echoes. With a 24-point grid, dictionary matching is limited to discrete grid values, whereas the lookup table interpolates between them. PERK shows the largest error near the lower end of its $T_2$ prior in this example. Mapping times are measured during the documentation build.
```

### Data requirements

- **Dictionary matching:** a grid. A temporal subspace reduces the length of each inner product to the basis rank. Grouping reduces the number of dictionary entries searched; too small a `prune` value can exclude the best match.
- **Lookup table:** one unknown, and a scalar feature (`combine`) that is monotonic in that parameter, such as the MP2RAGE unified image.
- **PERK:** a prior and the noise level of the scan. Mapping evaluates the feature projection once per voxel and applies a trained regression for each unknown.

### Nuisance parameters

A match using normalized correlation magnitude is invariant to a scalar receive phase and amplitude. The amplitude estimate is the measurement norm multiplied by the correlation magnitude and divided by the unnormalized atom norm. `PERK(normalize=True)` uses regression of the reciprocal signal norm to estimate amplitude. Effects that change the signal's relative evolution, such as transmit inhomogeneity or a magnitude-noise floor, must be modelled or otherwise accounted for.

### Uncertainty

PERK also regresses the absolute error of its training estimates on its features. This reflects error under the simulated prior and noise distribution, including potential bias; it is not a calibrated confidence interval for arbitrary acquisitions. Its dependence on the training signal amplitude and noise level should be considered when applying it to data. {func}`~blochsim.optim.crlb` instead computes a lower bound on the variance of locally unbiased estimators under the specified model and noise assumptions. The grid-based estimators do not implement an uncertainty estimate.



```{note}
API: {class}`~blochsim.estimators.DictionaryMatcher`, {class}`~blochsim.estimators.PERK`, {class}`~blochsim.estimators.LookupTable`.
```

```{tip}
Gallery:

- {doc}`../generated/autoexamples/02-parameter-inference/01-dictionary-matching`: an MRF train matched in full, in a rank-4 subspace, and in 32 groups.
- {doc}`../generated/autoexamples/02-parameter-inference/02-lookup-table`: MP2RAGE T1 by lookup table and by dictionary, against the number of grid points.
- {doc}`../generated/autoexamples/02-parameter-inference/03-nonlinear-least-squares`: multi-echo T2 with a noise-floor offset, fitted with bartorch's `apps.mobafit` and matched.
- {doc}`../generated/autoexamples/02-parameter-inference/04-perk`: PERK at three regression sizes, and its uncertainty against the Cramér-Rao bound.
```
