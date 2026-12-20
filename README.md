[![Tests](https://github.com/pulserver/blochsim/actions/workflows/test.yml/badge.svg)](https://github.com/pulserver/blochsim/actions/workflows/test.yml)
[![PyPI](https://img.shields.io/pypi/v/blochsim.svg)](https://pypi.org/project/blochsim/)
[![Docs](https://img.shields.io/badge/docs-latest-2b76ad)](https://pulserver.github.io/blochsim/latest/)
[![License: MIT](https://img.shields.io/badge/license-MIT-ffbd28.svg)](https://github.com/pulserver/blochsim/blob/main/LICENSE)

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pulserver/blochsim/main/docs/_static/blochsim-logo-dark.svg">
  <img src="https://raw.githubusercontent.com/pulserver/blochsim/main/docs/_static/blochsim-logo.svg" alt="blochsim" width="420">
</picture></p>

<p align="center"><b>BlochSim is a Python library for differentiable MR signal simulation in <a href="https://pytorch.org/">PyTorch</a> on CPU and GPU.</b></p>

<p align="center">Use the same signal model for parameter estimation, model-based reconstruction and sequence optimization.</p>

- **Documentation:** <https://pulserver.github.io/blochsim/latest/>
- **Source code:** <https://github.com/pulserver/blochsim>
- **Bug reports:** <https://github.com/pulserver/blochsim/issues>
- **Try it out:** [Course, lesson 1](https://pulserver.github.io/blochsim/latest/generated/autoexamples/01-framework/01-first-simulation.html)

## Main features

- **Signal models.** Analytical and extended phase graph models for spin echo, FSE, SPGR, bSSFP, MPRAGE, MP2RAGE, MR fingerprinting, Look-Locker, CEST, ASL and other sequence families.
- **Derivatives.** Tissue Jacobians and gradients of a differentiable objective with respect to supported sequence parameters.
- **Pulseq and MRD input.** Simulate RF and ADC event descriptions generated from a Pulseq file (for example with [pypulseqpp](https://pulserver.github.io/pypulseqpp/latest/)) or read from a [pulserver](https://pulserver.github.io/pulserver/latest/) MRD stream. A sequence-specific model supplies gradient dephasing and spoiling.
- **Parameter estimation.** Dictionary matching, lookup tables and PERK.
- **Model-based reconstruction.** Combine a voxel-wise signal model or temporal basis with encoding operators and solvers from [bartorch](https://pulserver.github.io/bartorch/latest/) or other reconstruction libraries.
- **Sequence optimization.** Optimize flip angles, timings or RF samples for differentiable objectives, including the Cramér–Rao bound.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pulserver/blochsim/main/docs/_static/blochsim-overview-dark.png">
  <img src="https://raw.githubusercontent.com/pulserver/blochsim/main/docs/_static/blochsim-overview.png" alt="An event description from Python, Pulseq or an MRD stream and the signal model that computes the signal and its derivatives." width="720">
</picture></p>

## How it works

Construct a signal model for the acquisition, then evaluate it at the desired tissue properties. Scalar inputs describe one voxel; array inputs describe a batch of voxels or a spatial map. Event-based models use the extended phase graph (EPG) formalism; analytical models evaluate a signal equation directly. The same model can be evaluated directly or passed to an estimator or reconstruction operator. Calculate tissue derivatives with `jacobian`, or differentiate a scalar objective through PyTorch to optimize sequence parameters.

BlochSim simulates voxel-wise signal evolution. It does not perform arbitrary gradient-waveform simulation, spatial encoding or scanner safety validation.

## Installation

```sh
pip install blochsim
pip install "blochsim[cu12]"  # GPU kernels, beside a CUDA 12 build of PyTorch
```

Requires Python 3.10 or later and PyTorch. Linux and Windows are supported; macOS CI and new wheel builds are temporarily suspended.

## Usage

```python
import torch

from blochsim.models import FSEModel

fse = FSEModel(ESP=5.0, TR=3000.0)  # ms
flip = torch.full((48,), 180.0)  # degrees, one per echo

signal = fse(flip=flip, T1=1000.0, T2=torch.tensor([80.0, 110.0, 2000.0]))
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

The state machine is the extended phase graph formalism ([Weigel, 2015](https://doi.org/10.1002/jmri.24619)).

## Contributing

Contributions are welcome; see the [developer guide](https://pulserver.github.io/blochsim/latest/developer-guide/index.html).

## License

MIT, see [LICENSE](https://github.com/pulserver/blochsim/blob/main/LICENSE).
