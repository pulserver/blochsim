# User guide

## Installation

Install PyTorch first, then blochsim. A CPU and a CUDA build of PyTorch share a
name and version and differ in the index they come from.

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

Use the tag for the installed driver, from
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
pip install blochsim
```

Python 3.10 or later.

| Extra | Command | Adds |
| --- | --- | --- |
| `cu11` | `pip install "blochsim[cu11]"` | GPU kernels for PyTorch built for CUDA 11.8 |
| `cu12` | `pip install "blochsim[cu12]"` | GPU kernels for PyTorch built for CUDA 12 |
| `cu13` | `pip install "blochsim[cu13]"` | GPU kernels for PyTorch built for CUDA 13 |
| `examples` | `pip install "blochsim[examples]"` | Packages the gallery imports |

The GPU kernels need an NVIDIA driver, not the CUDA toolkit. An extra that does
not match PyTorch's CUDA major version is refused, and the error names the one
to install. `blochsim.cuda_available()` is `True` with a CUDA device and the
GPU kernels. Without the kernels, a CUDA build of PyTorch runs on the CPU
kernels, and the first call large enough for a card warns with the extra to
install.

## Platforms

| Platform | Wheels | GPU kernels |
| --- | --- | --- |
| Linux | x86-64 and aarch64, glibc and musl | x86-64 |
| macOS | arm64 and x86-64 | none |
| Windows | AMD64 | none |

One wheel per platform serves every supported Python version. Other platforms
build the C++ kernels from source, which needs a C++17 compiler and CMake;
there is no pure-Python fallback.

## Configuration

| Variable | Default | Effect |
| --- | --- | --- |
| `BLOCHSIM_NUM_THREADS` | `torch.get_num_threads()` | Number of CPU kernel threads |

## Limits

- GPU kernels exist for Linux x86-64 only; there is no Metal path.
- A GPU launch holds at most 1024 state orders per block. A simulation with
  more, or a pooled one whose orders times pools exceed 1024, is refused.
- Several GPUs in one process are used; several processes or machines are not.

## Getting help

| Topic | Where |
| --- | --- |
| Questions, modelling advice | [GitHub Discussions](https://github.com/pulserver/blochsim/discussions) |
| Bugs, requests | [Issue tracker](https://github.com/pulserver/blochsim/issues/new/choose) |
| Vulnerabilities | [Private vulnerability reporting](https://github.com/pulserver/blochsim/security/advisories/new) |

A bug report carries a minimal script, the expected result and its reference (a
closed form, a published figure or another simulator), the full traceback, the
environment, and whether it happens on the CPU kernels, the GPU kernels or both.
Wrong physics is a bug report.
