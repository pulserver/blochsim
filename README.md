[![Tests](https://github.com/pulserver/blochsim/actions/workflows/test.yml/badge.svg)](https://github.com/pulserver/blochsim/actions/workflows/test.yml)
[![PyPI](https://img.shields.io/pypi/v/blochsim.svg)](https://pypi.org/project/blochsim/)
[![Docs](https://img.shields.io/badge/docs-latest-2b76ad)](https://pulserver.github.io/blochsim/latest/)
[![License: MIT](https://img.shields.io/badge/license-MIT-ffbd28.svg)](https://github.com/pulserver/blochsim/blob/main/LICENSE)

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pulserver/blochsim/main/docs/_static/blochsim-logo-dark.svg">
  <img src="https://raw.githubusercontent.com/pulserver/blochsim/main/docs/_static/blochsim-logo.svg" alt="blochsim" width="420">
</picture></p>

**Differentiable, GPU-accelerated simulation of MR sequences in PyTorch.**

- **Shipped signal models.** Spin echo, FSE, SPGR, bSSFP, MPRAGE, MP2RAGE, MR fingerprinting, Look-Locker, CEST, ASL and more.
- **Derivatives.** Jacobians with respect to tissue properties and `backward()` through the sequence, from the same fused kernels.
- **Pulseq and MRD.** A `.seq` file or a scanner's sequence description is simulated without restating its parameters.
- **Parameter estimation.** Dictionary matching, lookup tables and PERK.
- **Model-based reconstruction.** The signal model as a factor of the forward operator, linear or nonlinear.
- **Sequence design.** Flip angles, timings and RF samples optimized against the Cramér-Rao bound.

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

- [User guide](https://pulserver.github.io/blochsim/latest/user-guide/index.html): platforms, installation, support.
- [Explanations](https://pulserver.github.io/blochsim/latest/explanations/index.html): signal model, EPG, derivatives, execution, estimation, reconstruction, design.
- [Examples](https://pulserver.github.io/blochsim/latest/examples/index.html): course and applications.
- [API reference](https://pulserver.github.io/blochsim/latest/api/index.html): every public object.
- [Developer guide](https://pulserver.github.io/blochsim/latest/developer-guide/index.html): setup, conventions, kernels.

## Citation

```bibtex
@inproceedings{cencini2024torchepgx,
  title     = {Torch-{EPG}-{X}: a {GPU}-powered differentiable framework for the simulation of magnetization exchanging systems},
  author    = {Cencini, Matteo and Retico, Alessandra and Tosetti, Michela},
  booktitle = {Proceedings of the International Society for Magnetic Resonance in Medicine},
  pages     = {4341},
  year      = {2024}
}
```

## Contributing

See the [developer guide](https://pulserver.github.io/blochsim/latest/developer-guide/index.html).

## License

MIT, see [LICENSE](https://github.com/pulserver/blochsim/blob/main/LICENSE).
