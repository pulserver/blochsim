# Execution

```{admonition} TL;DR
:class: tldr

- Tensor-valued tissue inputs are simulated in parallel over CPU threads or GPUs.
- Large problems are cut into chunks of voxels sized to the free memory of each device.
- The packed sequence structure is reused across calls that change only values.
```

Fitting or designing the fast spin echo means simulating it, and its
derivatives, for every voxel of a volume. The execution policy sets where a simulation, a dictionary match or a
model-based reconstruction runs. Each simulator accepts scalar and tensor-valued inputs;
tensor-valued inputs are simulated in parallel, over multiple CPU threads or on
every GPU of the machine.

## Parallelism over voxels

Voxels do not interact, so a simulation of $N$ voxels is $N$ independent
evaluations of the same event stream. BlochSim parallelizes over them. On the
CPU the voxels are divided among threads. On a GPU each thread block takes a
group of voxels and walks the event stream once, keeping the state in
registers, which is why a large volume runs much faster than one voxel at a
time. A small simulation does not repay the cost of launching a kernel or
copying tensors to a card, and a large one can exceed the card's memory. The
execution policy chooses between the two from the size of the problem and
the memory that is free, and cuts what does not fit into chunks.

## Chunk size

A fast spin echo of $N$ voxels is split over $G$ cards. Each voxel needs $b$ bytes of
working memory on the card, and a card keeps a reserve $r$ of its free memory
for other processes. A chunk holds at most

$$
n = \min\left(\left\lceil \frac{N}{G} \right\rceil,\ \left\lfloor \frac{m - r}{b} \right\rfloor\right)
$$

voxels, where $m$ is the smallest free memory among the cards, in bytes. When
$N / G$ fits, every card takes one chunk of an even share. When it does not,
each card works through its share in chunks of $n$ voxels, one after another,
and writes each result into place before the next. The number of voxels a call
can carry is therefore bounded by time, not by memory.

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
- `execution="cpu"` keeps the work on the host threads; the default `"auto"`
  takes a GPU when {func}`~blochsim.cuda_available` returns `True`.
- The call is the same for one voxel and for a volume.

## Execution routes

```{figure} /generated/figures/execution_policy.png
:width: 100%
:alt: A decision fan from the problem to running in place or chunks over every card.

The two routes `execution="auto"` chooses between, per call, from the work
in the problem and the free memory each card reports.
```

### Route selection

The policy is `"auto"` unless the `execution=` argument of a simulator, of an
estimator's `map` or of a {class}`~blochsim.ModelOperator` names another. Work
is counted in (voxel, train, event) triples and compared with a crossover;
below it the call runs where its tensors are, and so does a call past it where
the GPU kernels are not installed ({func}`~blochsim.cuda_available`). Past it,
the voxels are cut into chunks no wider than an even share per card, and no
wider than the smallest card's free memory less a 512 MiB reserve allows, which
leaves room for other processes on a reconstruction server.

### Chunks

Each card runs its chunks on a stream of its own. A chunk leaving the host is
staged through pinned memory, so its transfer overlaps another chunk's
arithmetic; the events, the slice and lineshape tables and the pool indices
cross to each card once. Per-voxel answers are written into place on the
device the inputs came from, and the event gradients, to which every voxel
contributes, are added up. A slice profile keeps a voxel's copies along the
slice in one chunk.

### Structure and values

The first call walks the layout and packs the event stream. Later calls
rebuild only the durations, flip angles, phases and sample times, from an
affine map of the arguments; where that map does not hold, the simulator packs
every call instead. A rebound call agrees with a fresh packing to float32
round-off, since the same product is formed in a different order.

## Wrapping up

The FSE, with $B_1$ and its derivatives, can now be simulated for a whole volume. Simulation runs from tissue to signal; a measurement runs the other way, from the echoes to a $T_2$ map ({doc}`parameter-estimation`).

```{note}
API: {func}`~blochsim.cuda_available`, the `execution=` argument of {meth}`~blochsim.Simulator.simulate`.
```

```{tip}
Gallery:

- {doc}`../generated/autoexamples/01-framework/01-first-simulation`: a simulation forced onto the host.
- {doc}`../generated/autoexamples/02-parameter-inference/01-dictionary-matching`: a dictionary match under `execution="auto"`.
- {doc}`../generated/autoexamples/03-sequence-optimization/01-echo-train-design`: a design loop over a resolved structure.
```
