"""The shipped simulators are written with the public API alone.

A shipped simulator is what a user writing a new one reads first, so it calls
only what that user can call: names in ``blochsim.__all__`` or
``blochsim.sequence.__all__``, and helpers of the simulators package itself.
"""

import ast
from pathlib import Path

import pytest

import blochsim
import blochsim.operators
import blochsim.sequence

SIMULATORS = Path(blochsim.__file__).parent / "models"
PUBLIC = {*blochsim.__all__, *blochsim.sequence.__all__, *blochsim.operators.__all__}


def _imports(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module != "__future__":
            yield node


@pytest.mark.parametrize(
    "path", sorted(SIMULATORS.glob("*.py")), ids=lambda path: path.name
)
def test_a_shipped_simulator_imports_public_names_only(path):
    for node in _imports(path):
        names = {alias.name for alias in node.names}
        from_engine = node.level >= 2 or (node.module or "").startswith("blochsim")
        if not from_engine:
            continue
        assert names <= PUBLIC, f"{path.name}:{node.lineno} imports {names - PUBLIC}"
