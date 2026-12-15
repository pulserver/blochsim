# Workflow

Running the tests, opening a pull request, and the code of conduct
contributions follow.

```{contents}
:local:
:depth: 2
```

(dev-tests)=

## Tests

```sh
pytest tests/                     # everything, with coverage
pytest tests/epg/test_shift.py -k inversion
pytest tests/ -n auto             # across cores
```

Coverage is on through `addopts` and writes `coverage.xml`. `tests/epg/` pins
each operator of the state machine against a closed form; the other
directories mirror the subpackages.

On Linux the GPU kernels are also compiled for the host, and
`tests/sequence/test_host_kernels.py` and `test_many_pools_host.py` hold them
to the C++ kernels. Tests that need a card skip without one.

A change to the physics comes with a test against something outside BlochSim:
a closed form, a published figure, or an isochromat summation written in the
test.

## Pull requests

1. Branch from `main` in your fork, one subject per branch.
2. Make the change with a test that fails without it.
3. Run what CI runs:

   ```sh
   pre-commit run --all-files
   pytest tests/
   bash scripts/build_docs.sh
   ```

4. Open the pull request. The template asks what the change does and how it
   was checked: the command and what it printed.
5. CI runs the hooks, the tests on Linux, macOS and Windows at Python 3.10 and
   3.14 with the kernels compiled fresh, and the documentation build. All of
   it has to pass.
6. Answer review with follow-up commits rather than a force-push, so the
   reviewer can see what changed.

Contributions follow the {ref}`code of conduct <dev-code-of-conduct>` and are
released under the {doc}`license <../misc/license>`.

(dev-code-of-conduct)=

## Code of conduct

Contributors follow the
[code of conduct](https://github.com/pulserver/blochsim/blob/main/CODE_OF_CONDUCT.md).
