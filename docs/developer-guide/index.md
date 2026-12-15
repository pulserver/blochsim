# Developer guide

## Development install

```bash
git clone https://github.com/pulserver/blochsim
cd blochsim
pip install -e ".[dev]"
pre-commit install
```

The install compiles the C++ kernels and needs a C++17 compiler and CMake. The
CUDA toolkit is needed only to compile the GPU kernels; on Linux they are also
compiled for the host, so they are tested without a card. A C++ edit needs the
install again, and a failed compile leaves the previous extension importable:

```bash
pip install -e ".[dev]" ; echo "exit: $?"
python -c "import blochsim._epg_cpu as k; print(k.__file__)"
```

## Repo structure

**src/blochsim/sequence**
: Events, operators and builders, and the dispatch to the kernels. `_parameters.py` is the parameter ABI that the Python dispatch, the C++ extension and the GPU kernels share.

**src/blochsim/_model**
: The signal model: physics, the simulator that orders events, and the binding that resolves a protocol's structure once.

**src/blochsim/simulators, estimators, optim**
: The shipped sequences and what is built on them. Anything specific to one sequence belongs in `simulators`.

**src/blochsim/trains**
: Refocusing-train design in double precision on the host, over NumPy with no PyTorch import.

**src/blochsim/_epg_cpu.cpp, _perk_cpu.cpp, _trains_cpu.cpp, _spinor_cpu.cpp**
: The CPU kernels. Every GPU path exists here too, and the two agree to float32 round-off.

**src/blochsim/_epg_kernels.hpp, _pools_kernels.hpp, _gpu.cu**
: The GPU kernels and their launchers.

**src/cuda**
: The per-CUDA-major packages `blochsim-cuda11`, `blochsim-cuda12` and `blochsim-cuda13`.

**tests**
: pytest suite; the subdirectories mirror the subpackages. `tests/epg` pins each operator against a closed form.

**examples**
: Gallery scripts, executed when the documentation is built.

**docs**
: Sphinx sources. `explanation_figures.py` draws the figures of the explanation pages at build time.

Packing and kernel design are in {doc}`internals/index`.

## Linting

We use ruff for formatting and linting; `pyproject.toml` is the whole configuration.

```bash
pre-commit run --all-files
```

A hook that rewrites a file fails the commit and leaves the fix in the working
tree. Review it, stage it and commit again. CI runs the same hooks on every
branch.

## Docstrings

We use numpydoc: a one-line summary, then Parameters, Returns, Raises and
Examples. Types go in the docstring, where they can be qualified, because the
API pages are built with typehints off. Tests check that every public object
documents Parameters, Returns and Examples and that its examples run.

Comments and docstrings describe the code as it is. A comment explains a
non-obvious algorithm or a choice a reader would otherwise undo; otherwise we
use a well-named function or a test that states the invariant.

## Naming convention

We follow PEP 8.

- Units are public at the edges and internal underneath: callers use milliseconds, degrees and Hz; a description timestamps in microseconds and carries radians.
- The unit is part of the identifier (`duration_s`, `flip_rad`, `t1_ms`), not of a comment.
- A signal model is a {class}`~blochsim.Simulator` subclass: a handler per kind of event and a layout of one repetition.
- A Course lesson is one of the numbered gallery pages read in order; an Application stands alone and names the lessons it assumes.

## Testing

```bash
pytest tests/
pytest tests/epg/test_shift.py -k inversion
pytest tests/ -n auto
```

Tests are plain functions and fixtures; a test name states the invariant it
protects. Tests that need a card skip without one. A change to the physics
comes with a test against something outside blochsim: a closed form, a
published figure, or an isochromat summation written in the test. Whatever
changes in one kernel changes in the other, and
`tests/sequence/test_host_kernels.py` holds the GPU kernels to the C++ kernels.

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
`docs/examples/index.md` and to the Course or Applications table.

## Pull requests

1. Fork the repository and branch from `main`, one subject per branch.
2. Make the change with a test that fails without it.
3. Run `pre-commit run --all-files`, `pytest tests/` and `bash scripts/build_docs.sh`.
4. Open the pull request against `main` with what changed and how it was checked.
5. Answer review with follow-up commits.

## Release strategy

The version comes from the git tag through setuptools-scm. The `Tag`
workflow tags a commit of `main` as `vX.Y.Z` and starts the `Wheels` workflow,
which builds and tests the wheels and publishes to PyPI by trusted publishing.

## Compatibility

- Python 3.10 or later.
- The latest stable PyTorch release.

```{toctree}
:hidden:

internals/index
```
