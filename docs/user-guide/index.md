# User guide

```{contents}
:local:
:depth: 2
```

## Requirements

- Python 3.10 or later.
- PyTorch.
- A C++17 compiler and CMake, only when installing from source.

| Platform | Wheels | GPU kernels |
| --- | --- | --- |
| Linux | x86-64 and aarch64, glibc and musl | x86-64 |
| macOS | arm64 and x86-64 | none |
| Windows | AMD64 | none |

One wheel per platform serves every supported Python version. There is no
pure-Python fallback.

## Installation

Create an environment, install PyTorch, then install BlochSim.

::::{tab-set}

:::{tab-item} venv
:sync: venv

```sh
python -m venv ~/envs/blochsim
source ~/envs/blochsim/bin/activate     # Windows: ~\envs\blochsim\Scripts\activate
python -m pip install --upgrade pip
```
:::

:::{tab-item} conda
:sync: conda

```sh
conda create -n blochsim python=3.12
conda activate blochsim
```

BlochSim has no conda package; install it with `pip`.
:::

:::{tab-item} uv
:sync: uv

```sh
uv venv --python 3.12 ~/envs/blochsim
source ~/envs/blochsim/bin/activate
```

Use `uv pip install` for `pip install` below.
:::

::::

### PyTorch

A CPU build and a CUDA build of PyTorch share a name and version and differ in
the index they come from.

::::{tab-set}

:::{tab-item} CPU
:sync: cpu

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
```
:::

:::{tab-item} NVIDIA GPU
:sync: cuda

```sh
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Replace `cu128` with the tag for the installed driver, from
[pytorch.org](https://pytorch.org/get-started/locally/).
:::

:::{tab-item} macOS
:sync: mac

```sh
pip install torch
```
:::

::::

```sh
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

A CUDA build prints a CUDA version and `True`; a CPU build prints `None` and
`False`.

### BlochSim

```sh
pip install blochsim            # CPU kernels
pip install "blochsim[cu12]"    # plus GPU kernels, for a CUDA 12 PyTorch
```

| Extra | PyTorch build |
| --- | --- |
| `cu11` | CUDA 11.8 |
| `cu12` | CUDA 12 |
| `cu13` | CUDA 13 |
| `examples` | Packages the gallery imports |

The GPU kernels need an NVIDIA driver, not the CUDA toolkit. BlochSim refuses
an extra that does not match PyTorch's CUDA major version and names the one to
install.

```sh
python -c "import blochsim; print(blochsim.cuda_available())"
```

`True` needs a CUDA device and the GPU kernels. Without the kernels, a CUDA
build of PyTorch runs every simulation on the CPU kernels, and the first call
large enough for a card warns with the extra to install.

## Configuration

| Variable | Effect |
| --- | --- |
| `BLOCHSIM_NUM_THREADS` | CPU kernel threads; default `torch.get_num_threads()` |

## Limits

- GPU kernels: Linux x86-64 only. No Metal path; macOS runs the CPU kernels.
- A GPU launch holds at most 1024 state orders per block; a simulation with
  more, or a pooled one whose orders times pools exceed 1024, is refused.
- Several GPUs in one process are used; several processes or machines are not.

## Support

Questions go to
[Discussions](https://github.com/pulserver/blochsim/discussions). Bugs and
requests go to [Issues](https://github.com/pulserver/blochsim/issues/new/choose);
the form asks for:

- a minimal script that reproduces it;
- the expected result and its reference: a closed form, a published figure or
  another simulator;
- the full traceback;
- the environment, from the command the form prints;
- whether it happens on the CPU kernels, the GPU kernels, or both.

Report vulnerabilities as a draft advisory from the
[Security tab](https://github.com/pulserver/blochsim/security/advisories/new)
or to the address in the
[security policy](https://github.com/pulserver/blochsim/blob/main/SECURITY.md).
Wrong physics is a bug report.
