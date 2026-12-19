# Sequence design

```{eval-rst}
.. currentmodule:: blochsim.optim
```

Optimize a differentiable objective with respect to sequence parameters; see
{doc}`../explanations/sequence-design`.

{class}`SequenceDesign` specifies the objective and variables. {class}`Bounded` parameterizes a variable within an interval. {func}`crlb` computes the Cramér–Rao variance bounds from a signal Jacobian and noise model.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.optim.Bounded` | Initial value and lower and upper bounds of an optimization variable. |
| {obj}`~blochsim.optim.SequenceDesign` | Minimize a differentiable objective over acquisition parameters. |
| {obj}`~blochsim.optim.crlb` | Cramér–Rao lower bound on the variance of each parameter. |
