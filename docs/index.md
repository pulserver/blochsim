```{image} _static/blochsim-logo.svg
:class: only-light
:alt: BlochSim
:width: 420px
:align: center
```

```{image} _static/blochsim-logo-dark.svg
:class: only-dark
:alt: BlochSim
:width: 420px
:align: center
```

# BlochSim

**Differentiable, GPU-accelerated simulation of MR sequences in PyTorch.**

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Shipped signal models
Spin echo, FSE, SPGR, bSSFP, MPRAGE, MP2RAGE, MR fingerprinting,
Look-Locker, CEST, ASL and more.
:::

:::{grid-item-card} Derivatives
Jacobians with respect to tissue properties and `backward()` through the
sequence, from the same fused kernels.
:::

:::{grid-item-card} Pulseq and MRD
A `.seq` file or a scanner's sequence description is simulated without
restating its parameters.
:::

:::{grid-item-card} Parameter estimation
Dictionary matching, lookup tables and PERK.
:::

:::{grid-item-card} Model-based reconstruction
The signal model as a factor of the forward operator, linear or nonlinear.
:::

:::{grid-item-card} Sequence design
Flip angles, timings and RF samples optimized against the Cramér-Rao bound.
:::

::::

```{figure} /generated/figures/signal_model.png
:width: 100%
:alt: A description from the layout, a Pulseq file or an MRD stream, played by the handlers into the signal and its derivatives.
```

## How it works

1. Construct a simulator from the sequence parameters: flip angles, TR, echo spacing.
2. Call `simulate` with the tissue properties; scalars give one voxel, tensors give maps.
3. The sequence is played once as a stream of events through an EPG state machine, on the CPU or the GPU.
4. `jacobian` returns tissue derivatives; `backward()` returns sequence derivatives.

## Installation

```sh
pip install blochsim
pip install "blochsim[cu12]"  # GPU kernels, beside a CUDA 12 build of PyTorch
```

## Usage

```python
import torch

from blochsim.simulators import FSESimulator

fse = FSESimulator(ESP=5.0, TR=3000.0)  # ms
flip = torch.full((48,), 180.0)  # degrees, one per echo

signal = fse.simulate(flip=flip, T1=1000.0, T2=torch.tensor([80.0, 110.0, 2000.0]))
signal, dT2 = fse.jacobian("T2", flip=flip, T1=1000.0, T2=80.0)
```

## Documentation

- {doc}`User guide <user-guide/index>`: platforms, installation, support.
- {doc}`Explanations <explanations/index>`: signal model, EPG, derivatives, execution, estimation, reconstruction, design.
- {doc}`Examples <examples/index>`: course and applications.
- {doc}`API reference <api/index>`: every public object.
- {doc}`Developer guide <developer-guide/index>`: setup, conventions, kernels.

## Citation

```{code-block} bibtex
@inproceedings{cencini2024torchepgx,
  title     = {Torch-{EPG}-{X}: a {GPU}-powered differentiable framework for the simulation of magnetization exchanging systems},
  author    = {Cencini, Matteo and Retico, Alessandra and Tosetti, Michela},
  booktitle = {Proceedings of the International Society for Magnetic Resonance in Medicine},
  pages     = {4341},
  year      = {2024}
}
```

## Contributing

See the {doc}`developer guide <developer-guide/index>`.

## License

MIT.

```{toctree}
:hidden:
:maxdepth: 2

user-guide/index
developer-guide/index
explanations/index
examples/index
api/index
misc/index
```
