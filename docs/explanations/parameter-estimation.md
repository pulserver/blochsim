# Parameter estimation

```{admonition} TL;DR
:class: tldr

- Estimation inverts the signal model: from echo images to $T_2$, $B_1$ and $M_0$ maps.
- Dictionary matching, lookup tables and PERK trade grid size, speed and uncertainty differently.
- Nuisance parameters such as $B_1$ are estimated alongside, or they bias the map.
```

The previous pages compute the echoes of the fast spin echo from $T_2$; this
page inverts them. An estimator takes the simulator of the acquisition and the range of each
unknown, and returns parameter maps from a measured volume.

## The inverse problem

A simulator gives the signal $s(\theta)$ of a tissue with properties
$\theta$. Parameter estimation is the inverse: given a measured $y$, find the
$\theta$ that explains it. Because the signal is not an invertible formula for
most sequences, every estimator uses simulations of the sequence:

- **Dictionary matching** simulates $s(\theta)$ on a grid, normalizes each
  signal, and for each voxel picks the grid point whose signal has the largest
  inner product with the measurement. The scale of the match gives $M_0$. The
  precision is limited by the grid spacing.
- **Lookup tables** apply when one property is unknown and some combination of
  the measurements, such as the MP2RAGE ratio, is monotonic in it. The
  simulated curve is inverted by interpolation.
- **PERK** simulates training examples from a prior over the properties and
  learns a kernel regression from signal features to properties. Mapping is one
  projection per voxel, and the regression also estimates its own uncertainty.
- **Nonlinear least squares** descends the misfit $\lVert y - s(\theta)\rVert^2$
  with the Jacobian ({doc}`derivatives`), one voxel at a time.

The choice trades accuracy against cost: a grid grows with the product of the
parameter ranges, a fit grows by one Jacobian column per parameter, and PERK
depends on how well its prior covers the tissue.

## Matching two echoes

A dictionary holds two atoms, the first two echoes of the fast spin echo for
two values of $T_2$: $d_1 = (1, 0.5)$, where $e^{-\mathrm{ESP}/T_2} = 0.5$, and
$d_2 = (1, 1)$, the limit of a very long $T_2$. The
measurement is $y = (0.9, 0.6)$. Matching normalizes the atoms and the
measurement and compares them by inner product:

$$
\hat d_1 = (0.894, 0.447), \quad \hat d_2 = (0.707, 0.707), \quad \hat y = (0.832, 0.555),
$$

giving the scores $\hat y \cdot \hat d_1 = 0.992$ and $\hat y \cdot \hat d_2 = 0.980$. The
voxel takes the $T_2$ of $d_1$. The scale of the match gives $M_0$:

$$
\hat M_0 = \frac{\lVert y \rVert \, (\hat y \cdot \hat d_1)}{\lVert d_1 \rVert} = \frac{1.082 \times 0.992}{1.118} = 0.96,
$$

where $\lVert\cdot\rVert$ is the Euclidean norm; it is the least-squares coefficient
of $y$ on $d_1$. With more atoms the match is one matrix product per voxel;
the property is read from the best-scoring row and is limited by the grid
spacing.

For the real FSE, the dictionary also spans $B_1$ as a nuisance parameter. A
voxel at $B_1 = 0.7$ is then matched to an atom that carries the same
stimulated echoes, so its $T_2$ is read correctly where an exponential fit is
not.

## Estimation in code

```python
from blochsim.estimators import DictionaryMatcher

fse = FSESimulator(flip=[180.0] * 8, ESP=10.0, TR=3000.0)
T2, B1 = torch.meshgrid(
    torch.linspace(20.0, 200.0, 91), torch.linspace(0.5, 1.2, 15), indexing="ij"
)
matcher = DictionaryMatcher(fse).fit(T2=T2.flatten(), B1=B1.flatten(), T1=830.0, M0=1.0)
matcher(fse.simulate(T1=830.0, T2=80.0, B1=0.7))
```

```text
{'T2': tensor(80.), 'B1': tensor(0.7000), 'T1': tensor(830.), 'M0': tensor(1.0000)}
```

- `fit` simulates the dictionary: one entry per grid point, $T_2$ and $B_1$
  sampled jointly, $T_1$ held fixed.
- Calling the matcher on measured echoes returns the grid point of highest
  normalized correlation, and the scale $M_0$.
- $B_1$ is estimated beside $T_2$, so the 126° refocusing no longer biases the
  $T_2$ map.

## Estimator properties

```{figure} /generated/figures/parameter_estimation.png
:width: 100%
:alt: Relative T2 error across the T2 range for five estimators, and median error against mapping time per voxel.

T2 and M0 from a 16-echo spin echo at 1 % noise. The lookup table reads the
ratio of late to early echoes. On the same 24-point grid the dictionary is
limited by the spacing and the table is not. PERK is least
accurate at the short-T2 end of its prior. Times are measured at build time.
```

### Data requirements

- **Dictionary matching:** a grid. A subspace shortens each inner product to the rank; grouping reduces how many are taken. A `prune` set too small can exclude the group holding the match.
- **Lookup table:** one unknown, and a `combine` that is monotonic in it, such as the MP2RAGE unified image.
- **PERK:** a prior and the noise level of the scan. Mapping costs one feature projection per voxel, whatever the number of unknowns.

### Nuisance parameters

Normalization removes M0 and the receive phase from a match. M0 is recovered as
the measurement norm times the score divided by the atom norm;
`PERK(normalize=True)` regresses the reciprocal signal norm instead. A nuisance
parameter that survives normalization, such as the noise floor of a magnitude
image, has to be put on the grid.

### Uncertainty

PERK regresses the absolute error of its training estimates on its features,
so its uncertainty includes the bias toward the prior; it holds at the signal
amplitude it was trained at. It is read against {func}`~blochsim.optim.crlb`,
the bound for an unbiased estimator. Grid methods raise
`NotImplementedError` when asked for one.

## Wrapping up

Every estimator here needs one image per echo. An FSE acquired fast leaves each echo undersampled, the echo images alias, and the $T_2$ map inherits the aliasing. The next page fits the map to the k-space instead ({doc}`model-based-reconstruction`).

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
