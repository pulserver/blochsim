# Execution

```{admonition} TL;DR
:class: tldr

- Array-valued tissue inputs can be simulated in parallel over CPU threads or GPUs.
- Large GPU workloads are split into voxel chunks according to available memory.
- A packed sequence can be reused when its event structure is unchanged and the protocol values can be rebound.
```

The execution policy determines where and how a simulation, parameter-estimation step or model-based reconstruction is evaluated. This is particularly important for volumetric simulation and repeated evaluations of a signal model.

## Parallelism over voxels

A voxel-wise simulation of $N$ voxels comprises independent magnetization evolutions. BlochSim therefore parallelizes over the voxel axis. On the CPU this work is divided among worker threads; GPU kernels use parallel threads and tile the configuration states. For small inputs, transferring arrays to a GPU may cost more than evaluating them on their current device. Larger inputs may benefit from one or several GPUs, provided the GPU kernels are installed.

## Chunk size

For a workload of $N$ voxels distributed over $G$ compatible GPUs, assume each voxel requires $b$ bytes of device working memory. If $m$ is the smallest available memory among the devices and $r$ the memory reserve, an approximate chunk-size limit for the default automatic policy is

$$
n = \min\left(\left\lceil \frac{N}{G} \right\rceil,\ \left\lfloor \frac{m - r}{b} \right\rfloor\right).
$$

The policy divides the working set into chunks and dispatches them across devices. Chunking limits temporary device buffers; the input and result arrays still require memory on their home device. Explicit stream and budget settings can adjust chunk size and scheduling.

## Execution in code

```python
T2 = torch.full((100_000,), 80.0)
signal = fse.simulate(flip=flip, T1=830.0, T2=T2, B1=0.7, execution="cpu")
signal.shape
```

```text
torch.Size([100000, 8])
```

- A tensor-valued tissue property adds a leading voxel axis; the echo axis
  stays last.
- `execution="cpu"` selects host computation. The default `"auto"` offloads sufficiently large workloads when compatible GPU kernels are available (see {func}`~blochsim.cuda_available`).
- The call is the same for one voxel and for a volume.
- A closed-form simulator evaluates its analytical expression on the input tensor
  device using PyTorch; the EPG execution policy does not move this calculation.
  Place the tensors on the desired device for the analytical calculation.

## Execution routes

```{figure} /generated/figures/execution_policy.png
:width: 100%
:alt: A decision fan from the problem to running in place or chunks over every card.

Automatic execution policy. The estimated workload and reported free GPU
memory determine whether and how the simulation is distributed.
```

### Route selection

The default policy, `"auto"`, is available through the simulator, estimator or {class}`~blochsim.ModelOperator`. BlochSim estimates the work from the number of voxels, trains and events. Below the crossover, or if compatible GPU kernels are unavailable, it evaluates on the device of the input tensors. Above the estimated crossover, the policy can distribute chunks across compatible CUDA devices. The default memory reserve is 512 MiB per device.

### Chunks

Each GPU processes chunks on its CUDA stream. Transfers from the CPU use pinned memory so they can overlap computation where possible. Shared event data and pulse or pool tables are transferred to each device. Per-voxel results are assembled on the input device, and shared parameter gradients are summed over the chunks. The chunking preserves the association between each voxel and its slice profile.

### Structure and values

The first call evaluates the layout and packs the sequence structure. When the protocol-to-event mapping is affine and the structure is reusable, subsequent calls bind new flip angles, phases and durations without rebuilding the entire layout. A simulator with an unsupported mapping repacks the sequence on each call.



```{note}
API: {func}`~blochsim.cuda_available`, the `execution=` argument of {meth}`~blochsim.Simulator.simulate`.
```

```{tip}
Gallery:

- {doc}`../generated/autoexamples/01-framework/01-first-simulation`: a simulation forced onto the host.
- {doc}`../generated/autoexamples/02-parameter-inference/01-dictionary-matching`: a dictionary match under `execution="auto"`.
- {doc}`../generated/autoexamples/03-sequence-optimization/01-echo-train-design`: a design loop over a resolved structure.
```
