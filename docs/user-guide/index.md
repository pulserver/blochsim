# User guide

## Installation

Install PyTorch for the desired hardware before installing BlochSim. Select the CPU or CUDA wheel index appropriate for your system.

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

Choose a CUDA build compatible with your NVIDIA driver, as listed at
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
| `examples` | `pip install "blochsim[examples]"` | Dependencies used by the examples |

The prebuilt GPU kernels require an NVIDIA driver but not the CUDA toolkit. Install the extra matching the CUDA major version of PyTorch. `blochsim.cuda_available()` reports whether a CUDA device and compatible GPU kernels are available. With CPU-resident inputs, automatic execution uses the host kernels if the optional GPU kernels are missing; it warns when a workload would otherwise be offloaded.

## Platforms

| Platform | Wheels | GPU kernels |
| --- | --- | --- |
| Linux | x86-64 and aarch64, glibc and musl | x86-64 |
| macOS | arm64 and x86-64 | none |
| Windows | AMD64 | none |

Linux and Windows are tested in CI; the macOS wheels are checked by loading their kernels when they are built. macOS wheels may be added to a release after the others have been published; until then, `pip` builds the sdist on macOS.

The wheels use the CPython stable ABI and support Python 3.10 and later. Building the C++ kernels from source requires a C++17 compiler and CMake. No pure-Python fallback is provided.

## Configuration

| Variable | Default | Effect |
| --- | --- | --- |
| `BLOCHSIM_NUM_THREADS` | `torch.get_num_threads()` | Number of CPU kernel threads |

## Limits

- GPU kernels exist for Linux x86-64 only; there is no Metal path.
- The GPU implementation supports up to 1024 configuration orders per block. For multipool simulations, the product of the number of orders and pools must not exceed 1024.
- Automatic GPU execution can use multiple GPUs within one process. Distributed multi-process or multi-node simulation is not supported.

## Getting help

| Topic | Where |
| --- | --- |
| Questions, modelling advice | [GitHub Discussions](https://github.com/pulserver/blochsim/discussions) |
| Bugs, requests | [Issue tracker](https://github.com/pulserver/blochsim/issues/new/choose) |
| Vulnerabilities | [Private vulnerability reporting](https://github.com/pulserver/blochsim/security/advisories/new) |

For a bug report, include a minimal reproducible script, the expected result and its reference (an analytical solution, publication or independent simulator), the full traceback if applicable, and your environment. Specify whether the discrepancy occurs on the CPU, GPU or both. Scientific discrepancies are as important as software errors.
