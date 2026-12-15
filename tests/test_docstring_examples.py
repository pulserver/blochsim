"""Every Examples section of the public API runs and prints what it shows."""

import doctest
import importlib
import pkgutil

import pytest

import blochsim

MODULES = sorted(
    info.name
    for info in pkgutil.walk_packages(blochsim.__path__, "blochsim.")
    if "cuda" not in info.name and "_gpu" not in info.name
)


@pytest.mark.parametrize("name", MODULES)
def test_the_examples_of_a_module_run_as_written(name):
    module = importlib.import_module(name)
    failed, _ = doctest.testmod(
        module, optionflags=doctest.NORMALIZE_WHITESPACE, verbose=False
    )
    assert failed == 0
