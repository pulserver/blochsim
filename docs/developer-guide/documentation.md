# Documentation

The documentation uses the same structure as Pulserver, BARTorch and
pypulseqpp. Each section serves a different purpose.

| Section | Contents |
| --- | --- |
| User guide | Installation, supported platforms and usage. |
| Examples | Sequential Course lessons and independent Tours. |
| Explanations | Scientific concepts, equations and figures. |
| API reference | Public classes, methods, properties and functions. |
| Technical reference | Event formats, numerical algorithms and kernel conventions. |
| Developer guide | Development, testing and contribution procedures. |

## Writing

Use established MRI terminology and complete, direct sentences. Define
symbols, units, array shapes, axis ordering, coordinate frames and phase
conventions wherever they affect interpretation. Distinguish model assumptions,
mathematical identities and measured results. Explain a method once and link
to that explanation from the API and examples.

## Public API

Follow NumPy-style docstrings. Begin with a concise description of the
operation or class, followed by parameters, returns, restrictions and a short
executable example where applicable. State defaults and physical units
explicitly. Describe properties in the class's Attributes section where this
removes duplication; keep property-level docstrings for detailed contracts
and interactive Python help. Do not remove information solely to shorten
rendered pages.

Sequence parameters use milliseconds and degrees at the signal-model interface. Use `SignalModel` for the reusable acquisition model and `Simulator` for the consumer that evaluates it; reserve `*_sim` for the functional wrappers.
Sequence descriptions use microseconds and radians; low-level operators
use seconds and radians. Specify the units of any exception.

## Explanations and technical reference

Open each explanation with a TL;DR admonition of two or three concise bullets
using `:class: tldr`, followed by the scientific context. Use the technical
reference for detailed formats, implementation constraints and numerical
algorithms; do not mix these with developer procedures.

## Gallery

Use a **Learning objectives** list after the notebook's introduction. For a
Course lesson, identify the previous and next lessons; for a Tour, state the
prerequisites. Explain consequential choices and interpret the results without
narrating routine code. Figures use the shared figure style. Display axial head
images with the anterior at the top; apply the same display orientation to
reference, reconstruction, mask and error panels without changing numerical
data or acquisition coordinates.
