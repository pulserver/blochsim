# BlochSim

BlochSim simulates the signal of an MR sequence, and its derivatives, in
PyTorch, over many voxels at once on the CPU or an NVIDIA GPU. A sequence is
written once, as a signal model; derivatives, dictionary matching, parameter
estimation, model-based reconstruction and sequence design are written against
that model. Signal models are shipped for 26 sequences, and a Pulseq file or a
scanner's sequence description is simulated without restating its parameters.

```sh
pip install blochsim
```

| Section | Contents |
| --- | --- |
| {doc}`user-guide/index` | Platforms, installation, getting help |
| {doc}`explanations/index` | The signal model, the physics, derivatives, execution, estimation, reconstruction, design |
| {doc}`examples/index` | A five-lesson course and standalone applications |
| {doc}`api/index` | Every public object |
| {doc}`developer-guide/index` | Development setup, conventions, kernels |

BlochSim is the simulation engine of the Pulserver stack, beside pypulseqpp
(sequence design), bartorch (reconstruction) and pulserver (scanner
orchestration).

## Citation

BlochSim's state machine is the extended phase graph formalism
([Weigel, 2015](https://doi.org/10.1002/jmri.24619)). To cite the framework:

> Cencini M, Wang K, Huang S, Schulte RF, Sprenger T, Noll DC, Tosetti M,
> Nielsen J-F. Pulserver: an open-source Pulseq-based client-server framework
> for vendor agnostic, interactive MR sequence design. Proc. ISMRM 2025, #1275.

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
