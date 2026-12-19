# Sequence design

```{eval-rst}
.. currentmodule:: blochsim.optim
```

Optimize a differentiable objective with respect to sequence parameters; see
{doc}`../explanations/sequence-design`.

{class}`SequenceDesign` specifies the objective and variables. {class}`Bounded` parameterizes a variable within an interval. {func}`crlb` computes the Cramér–Rao variance bounds from a signal Jacobian and noise model.

| Object | Description |
| --- | --- |
| {obj}`~blochsim.optim.Bounded` | An initial value and the interval a designed parameter stays in. |
| {obj}`~blochsim.optim.SequenceDesign` | A cost, the parameters it is minimized over, and their limits. |
| {obj}`~blochsim.optim.crlb` | Cramer-Rao lower bound on the variance of each parameter. |
