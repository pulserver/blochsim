"""Every name a package exports is listed on the API page of its module."""

import importlib
import re
from pathlib import Path

import pytest

PAGES = Path(__file__).resolve().parents[1] / "docs" / "api"
CURRENT = re.compile(r"^\.\. currentmodule:: (\S+)$", re.M)
OBJECT = re.compile(r"^\|\s+(?:\{obj\})?`~?([^`]+)`\s+\|", re.M)


def _listed():
    listed = {}
    for page in sorted(PAGES.glob("*.md")):
        text = page.read_text(encoding="utf-8")
        module = CURRENT.search(text)
        if module is None:
            continue
        for name in OBJECT.findall(text):
            qualified = name if "." in name else f"{module.group(1)}.{name}"
            listed[qualified.rsplit(".", 1)[0]] = listed.get(
                qualified.rsplit(".", 1)[0], set()
            ) | {qualified.rsplit(".", 1)[1]}
    return listed


@pytest.mark.parametrize(
    "module",
    [
        "blochsim",
        "blochsim.sequence",
        "blochsim.operators",
        "blochsim.magnetization",
        "blochsim.models",
        "blochsim.simulators",
        "blochsim.estimators",
        "blochsim.optim",
        "blochsim.trains",
    ],
)
def test_every_exported_name_is_on_an_api_page(module):
    exported = set(importlib.import_module(module).__all__)
    missing = sorted(exported - _listed().get(module, set()))
    assert not missing, f"{module} exports names no API page lists: {missing}"
