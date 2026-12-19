"""Documentation navigation and notebook preambles follow the project family."""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def _toctree(path):
    match = re.search(r"^```\{toctree\}\n(.*?)^```", path.read_text(), re.M | re.S)
    assert match, path
    return [
        line.strip().lstrip("/")
        for line in match[1].splitlines()
        if line.strip() and not line.startswith(":")
    ]


def test_sidebar_order():
    assert _toctree(DOCS / "index.md") == [
        "user-guide/index",
        "examples/index",
        "explanations/index",
        "api/index",
        "technical-reference/index",
        "developer-guide/index",
        "misc/index",
    ]
    assert _toctree(DOCS / "examples/index.md") == ["course", "tours"]


@pytest.mark.parametrize(
    "script", sorted((ROOT / "examples").glob("*/*.py")), ids=lambda p: p.stem
)
def test_gallery_has_learning_objectives(script):
    opening = ast.get_docstring(ast.parse(script.read_text(encoding="utf-8")))
    assert "**Learning objectives**\n\n- " in opening


@pytest.mark.parametrize(
    "page", sorted((DOCS / "explanations").glob("*.md")), ids=lambda p: p.stem
)
def test_explanation_tldr(page):
    if page.stem == "index":
        assert "TL;DR" not in page.read_text()
    else:
        text = page.read_text()
        assert text.splitlines()[2:4] == ["```{admonition} TL;DR", ":class: tldr"]
