# Developer guide

This guide describes development and contribution procedures. Internal algorithms
and data representations are specified in the {doc}`../technical-reference/index`.

## Development install

```bash
git clone https://github.com/pulserver/blochsim
cd blochsim
pip install -e ".[dev]"
pre-commit install
```

The editable installation builds the C++ kernels using a C++17 compiler and CMake. The CUDA toolkit is needed for a source build of the GPU kernels; on Linux, host versions of these kernels also permit testing without a GPU. Reinstall after modifying native kernel source and check the installation exit status to avoid testing a stale extension.

## Repository structure

**src/blochsim/sequence**
: Events, operators and builders, and the dispatch to the kernels. `_parameters.py` is the parameter ABI that the Python dispatch, the C++ extension and the GPU kernels share.

**src/blochsim/_model**
: Signal-model classes, sequence event interpretation and reusable protocol bindings.

**src/blochsim/models, simulators, estimators, optim**
: Built-in signal models, one-shot simulation functions, tissue-parameter estimators and sequence optimization methods. Sequence-specific models belong in `models`; functional simulation wrappers belong in `simulators`.

**src/blochsim/trains**
: Double-precision CPU refocusing-train design with NumPy; independent of PyTorch.

**src/blochsim/_epg_cpu.cpp, _perk_cpu.cpp, _trains_cpu.cpp, _spinor_cpu.cpp**
: Native CPU kernels. CPU and CUDA implementations are checked for agreement within float32 precision.

**src/blochsim/_epg_kernels.hpp, _pools_kernels.hpp, _gpu.cu**
: The GPU kernels and their launchers.

**src/cuda**
: The per-CUDA-major packages `blochsim-cuda11`, `blochsim-cuda12` and `blochsim-cuda13`.

**tests**
: pytest suite; the subdirectories mirror the subpackages. `tests/epg` checks the operators against analytical results.

**examples**
: Gallery scripts, executed when the documentation is built.

**docs**
: Sphinx sources. `explanation_figures.py` draws the figures of the explanation pages at build time.

## Linting

We use ruff for formatting and linting; `pyproject.toml` is the whole configuration.

```bash
pre-commit run --all-files
```

A hook that rewrites a file fails the commit and leaves the fix in the working
tree. Review it, stage it and commit again. CI runs the same hooks on every
branch.

## Docstrings

Use NumPy-style docstrings: a concise summary, followed by Parameters, Returns, Raises and Examples as appropriate. Document types, units, array shapes and defaults in the relevant parameter descriptions; Sphinx suppresses annotations in API signatures. Automated documentation tests check the required sections and examples for public objects.

Follow the {doc}`documentation` guide. Describe current behavior rather than implementation history. Comments should explain non-obvious algorithms or invariants; avoid repeating what the code itself communicates.

## Naming convention

We follow PEP 8.

- Use milliseconds, degrees and Hz at the user-facing protocol interface; sequence descriptions store timestamps in microseconds and phases in radians. Kernel operators use seconds and radians.
- The unit is part of the identifier (`duration_s`, `flip_rad`, `t1_ms`), not of a comment.
- An event-based model subclasses {class}`~blochsim.EPGModel` and implements `layout()`. An analytical model subclasses {class}`~blochsim.ClosedFormModel` and implements `evaluate()`.
- A Course lesson is one of the numbered gallery pages read in order; a Tour stands alone and names the lessons it assumes.

## Testing

```bash
pytest tests/
pytest tests/epg/test_shift.py -k inversion
pytest tests/ -n auto
```

Write tests against independent physical references: an analytical result, published figure or independent isochromat simulation. Tests requiring a CUDA device skip when none is available. Update both kernel implementations for physics changes; `tests/sequence/test_host_kernels.py` compares the host-compiled GPU kernels with the CPU kernels.

## Building the Documentation

```bash
bash scripts/build_docs.sh            # incremental, examples executed
bash scripts/build_docs.sh --clean    # re-execute every example
python -m sphinx -n -D plot_gallery=0 docs docs/build/html   # without the gallery
```

Warnings are errors in CI. We check how additions render before requesting a
review. Figures are drawn in both themes with the colours of `docs/figure_style.py`
and a legend outside the axes.

## Adding new Examples

Examples are `.py` files in an `examples/` section with `# %%` cells; the
numeric prefix orders them and the module docstring becomes the page. Data must
be hosted publicly. A script is executed when the interpreter can import what
it imports, and its figures are drawn between `sphinx_gallery_start_ignore` and
`sphinx_gallery_end_ignore`. Each example has one scope. Add a row to
`docs/examples/index.md` and to the Course or Tours table.

## Pull requests

1. Fork the repository and branch from `main`, one subject per branch.
2. For behavioral changes, include a regression test that fails before the fix. For documentation changes, verify the rendered output and runnable examples.
3. Run `pre-commit run --all-files`, `pytest tests/` and `bash scripts/build_docs.sh`.
4. Open the pull request against `main` with what changed and how it was checked.
5. Answer review with follow-up commits.

## Release strategy

The package version is derived from the Git tag by setuptools-scm. Create a GitHub Release with a new `vX.Y.Z` tag targeting the intended commit on `main`. The tag starts the Wheels and Docs workflows for package publication and versioned documentation. Verify that both workflows complete and that the package is available on PyPI. The manual Tag workflow is an alternative, not a required step.

## Compatibility

- Python 3.10 or later.
- The latest stable PyTorch release.

```{toctree}
:hidden:

documentation
capabilities
```
