# Signal model

```{admonition} TL;DR
:class: tldr

- A signal model predicts the MR signal for specified tissue properties and sequence parameters.
- Imperfect refocusing produces stimulated echoes, so a mono-exponential fit to an FSE echo train can bias $T_2$.
- The model defines the sequence timing and the magnetization operators associated with its events.
```

BlochSim computes voxel-wise MR signals and their derivatives. Event-based models use the extended phase graph (EPG) formalism, while analytical models evaluate a signal equation directly. The same model can be used for parameter estimation, model-based reconstruction and sequence optimization.

## A non-ideal fast spin echo

Consider an illustrative fast spin echo (FSE) sequence at 7 T, with $T_1 = 830$ ms, $T_2 = 80$ ms, eight nominal 180° refocusing pulses, echo spacing (ESP) of 10 ms and repetition time of 3 s. In a region where the transmit field is 70% of its nominal value ($B_1 = 0.7$), the effective excitation and refocusing angles are 63° and 126°, respectively.

For an ideal spin-echo train with a 90° excitation, 180° refocusing pulses and full longitudinal recovery,

$$
s_n = M_0\, e^{-n\,\mathrm{ESP}/T_2},
$$

where $M_0$ is the equilibrium magnetization and $n$ is the echo number. A finite TR reduces the magnetization available at excitation. The following simulation compares the nominal and reduced transmit fields:

```python
import torch
from blochsim.models import FSEModel

fse = FSEModel(ESP=10.0, TR=3000.0)  # ms
flip = torch.full((8,), 180.0)  # degrees
ideal = fse(flip=flip, T1=830.0, T2=80.0)
real = fse(flip=flip, T1=830.0, T2=80.0, B1=0.7)
```

```text
|ideal|: 0.856 0.756 0.667 0.589 0.519 0.458 0.404 0.357
|real| : 0.608 0.673 0.522 0.500 0.441 0.391 0.346 0.321
```

The ideal train follows the expected exponential decay, with its amplitude reduced by incomplete $T_1$ recovery. At $B_1 = 0.7$, the second echo is brighter than the first: imperfect refocusing generates coherence pathways that contribute stimulated echoes at later echo times. A mono-exponential fit cannot account for this signal evolution and can yield a biased $T_2$ estimate.

These results are for the second repetition, starting the first from equilibrium. Use `repetitions="auto"` when a periodic steady state is required and two repetitions are insufficient, for instance with imperfect excitation.

## Sequences, tissues and signals

A signal model is a function

$$
s = M(\text{sequence parameters},\ \text{tissue properties}).
$$

For event-based simulation, a sequence is represented by RF pulses, readouts and free-evolution intervals. Each operates on the voxel's magnetization state ({doc}`epg`). Tissue properties include $T_1$, $T_2$ and, where supported, transmit and off-resonance fields, diffusion or exchange rates. The sequence parameters specify its timing and pulse characteristics.

An event-based signal model specifies two things:

- The *layout* specifies the events and their timing for a protocol constructed in Python.
- The *handlers* specify how each event affects the magnetization, including the integer EPG shifts or spoiling associated with the gradients.

For example, a saturation-recovery experiment consists of a saturation pulse, a recovery interval and a readout. Its layout specifies the recovery times and its handlers implement those magnetization operations. A model can use the same handlers with a description imported from a Pulseq file or MRD stream ({doc}`description`). The description contains the RF and ADC events and their timing but does not model arbitrary gradient waveforms.

## Evaluate a model

A model is callable and stores default acquisition parameters. `Simulator` wraps a model to evaluate the signal and optionally its tissue Jacobian. The functions in `blochsim.simulators` construct the corresponding model and evaluate it in one call:

```python
from blochsim import Simulator
from blochsim.simulators import fse_sim

signal, derivative = Simulator(fse).simulate(flip=flip, T1=830.0, T2=80.0, diff="T2")
signal = fse_sim(ESP=10.0, TR=3000.0, flip=flip, T1=830.0, T2=80.0)
```

Estimators, sequence-design objectives and reconstruction operators consume the same signal model directly.

## Conventions

- Sequence parameters are expressed in milliseconds and degrees at the public API; event operators use seconds and radians.
- The signal uses the units of the equilibrium magnetization ($M_0$). Its shape for one train is `(*voxel_shape, samples)`.
- Tissue properties may be scalar or array-valued and are broadcast to a common voxel shape.
- Available physics depends on the selected model and the supplied tissue properties.

## Handlers and layout

```{figure} /generated/figures/signal_model.png
:width: 100%
:alt: Three sources of a description, the description, the handlers, and the signal.

A description comes from the layout, a Pulseq file or an MRD stream. The model applies the corresponding event operators and computes the signal and its derivatives.
```

### Properties and operators

The `properties` mapping declares the model's tissue parameters; `tissue_defaults` specifies default property values. The `handlers` attribute declares an `EventHandlers` mapping of RF and ADC roles to operator factories. Assign individual operators to describe the physical assumptions of the sequence; use `dataclasses.replace` to customize one handler on a class or instance.

RF events are dispatched according to their use tags (`excitation`, `refocusing`, `inversion`, `saturation`, `preparation` or `other`); an untagged pulse uses the excitation handler. ADC events use `readout`, and intervals between events use `delay`. The built-in readout operators `sample_then_spoil`, `sample_then_shift`, `sample_then_wait` and `sample_echo_center` implement the corresponding spoiling and refocusing conventions.

### Layout

The `layout` method accepts sequence parameters in milliseconds and degrees and returns timed operators in seconds and radians, normally using `self.handlers`. The FSE layout, for example, places the excitation first, followed by refocusing pulses separated by ESP and readouts at the echo times.

BlochSim can reuse the packed event structure when the layout depends affinely on the protocol values ({doc}`execution`).



```{note}
API: {class}`~blochsim.SignalModel`, {func}`~blochsim.simulate`, {func}`~blochsim.sequence.combine_operators`.
```

```{tip}
Gallery:

- {doc}`../generated/autoexamples/01-framework/01-first-simulation`: simulation of three tissues using a built-in model.
- {doc}`../generated/autoexamples/01-framework/02-sequence-operators`: operators, event handlers and a spin echo built from them.
- {doc}`../generated/autoexamples/01-framework/03-custom-signal-model`: implementation of an FSE signal model and validation of a saturation-recovery model.
- {doc}`../generated/autoexamples/01-framework/04-closed-form-signal-model`: comparison of custom and built-in analytical spin-echo models.
- {doc}`../generated/autoexamples/01-framework/06-description-based-simulation`: one description, two sets of handlers.
- {doc}`../generated/autoexamples/01-framework/07-custom-operator`: new operators composed with `@`.
```
