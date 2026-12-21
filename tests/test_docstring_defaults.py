"""Consistency checks for defaults in NumPy-style callable docstrings."""

import ast
import importlib
import math
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SOURCES = [
    *ROOT.joinpath("src/blochsim").rglob("*.py"),
]
HEADER = re.compile(r"^([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*:\s*(.+)$")
DEFAULT = re.compile(r"(?:^|,\s*)default\s*=\s*(.+)$")


def _callables(path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        target = node
        if isinstance(node, ast.ClassDef):
            target = next(
                (
                    item
                    for item in node.body
                    if isinstance(item, ast.FunctionDef)
                    and item.name in {"__init__", "init_module", "layout", "_signal"}
                ),
                None,
            )
        if not isinstance(target, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        doc = ast.get_docstring(node, clean=True)
        if doc and (
            "Parameters\n----------" in doc
            or "Other Parameters\n----------------" in doc
        ):
            yield node, target, doc


def _documented_parameters(doc):
    lines = doc.splitlines()
    out = {}
    section = None
    for index, line in enumerate(lines):
        underline = lines[index + 1] if index + 1 < len(lines) else ""
        if underline and set(underline) == {"-"} and len(underline) >= len(line):
            section = line.strip()
            continue
        if section not in {"Parameters", "Other Parameters"} or set(line) == {"-"}:
            continue
        match = HEADER.match(line)
        if match:
            for name in map(str.strip, match.group(1).split(",")):
                out[name] = match.group(2)
    return out


def _signature_defaults(node):
    positional = node.args.posonlyargs + node.args.args
    args = positional + node.args.kwonlyargs
    defaults = (
        [None] * (len(positional) - len(node.args.defaults))
        + list(node.args.defaults)
        + list(node.args.kw_defaults)
    )
    return {
        arg.arg: None if default is None else ast.unparse(default)
        for arg, default in zip(args, defaults, strict=True)
    }


def _module(path):
    relative = path.relative_to(ROOT / "src").with_suffix("")
    return importlib.import_module(".".join(relative.parts).removesuffix(".__init__"))


def _value(text, namespace):
    try:
        return eval(text, {"pi": math.pi, **vars(namespace)})  # noqa: S307
    except Exception:
        return text


def _same(stated, expected, module):
    """Whether a documented default states the signature's, by value."""
    if stated == expected:
        return True
    actual = _value(expected, module)
    if not isinstance(actual, (type(None), bool, int, float, str, tuple)):
        # A private sentinel: the docstring states the default it stands for.
        return stated is not None
    return stated is not None and _value(stated, module) == actual


CASES = [
    (path, owner, function, doc)
    for path in SOURCES
    for owner, function, doc in _callables(path)
]


@pytest.mark.parametrize(
    "path,owner,function,doc",
    CASES,
    ids=lambda value: str(value) if isinstance(value, Path) else None,
)
def test_documented_defaults_match_python_signatures(path, owner, function, doc):
    """Documented callable parameters state exactly the Python signature default."""
    documented = _documented_parameters(doc)
    defaults = _signature_defaults(function)
    errors = []
    for name, type_spec in documented.items():
        if name not in defaults or name in {"self", "cls"}:
            continue
        match = DEFAULT.search(type_spec)
        stated = match.group(1).strip() if match else None
        expected = defaults[name]
        if expected is None and stated is not None:
            errors.append(f"{name} is required but documents default={stated}")
        elif expected is not None and not _same(stated, expected, _module(path)):
            errors.append(
                f"{name} documents {stated!r}; signature default is {expected!r}"
            )
        if "optional" in type_spec:
            errors.append(f"{name} uses 'optional' instead of an explicit default")
    assert not errors, f"{path}:{owner.lineno}: " + "; ".join(errors)


def _section_fields(doc, heading):
    """Read NumPy-style field names without matching indented prose."""
    lines = doc.splitlines()
    section = None
    fields = set()
    for index, line in enumerate(lines):
        following = lines[index + 1] if index + 1 < len(lines) else ""
        if following and set(following) == {"-"} and not line.startswith(" "):
            section = line
        if section == heading:
            m = HEADER.match(line)
            if m:
                fields.update(name.strip() for name in m.group(1).split(","))
    return fields


def test_catalogue_distinguishes_protocol_from_tissue():
    """Model class docs must not present tissue inputs as constructor parameters."""
    import inspect

    from blochsim import EPGModel, models
    from blochsim.sequence._parameters import PUBLIC_PROPERTIES

    base_parameters = set(inspect.signature(EPGModel).parameters)
    for name in models.__all__:
        cls = getattr(models, name)
        if not inspect.isclass(cls):
            continue
        doc = inspect.getdoc(cls)
        protocol = _section_fields(doc, "Parameters")
        tissue = _section_fields(doc, "Tissue properties")
        assert not protocol & set(cls.properties), name
        assert not protocol & tissue, name
        assert "Other Parameters\n----------------" not in doc, name
        signature = set(inspect.signature(cls).parameters)
        if issubclass(cls, EPGModel):
            signature |= base_parameters | set(inspect.signature(cls.layout).parameters)
            if cls._protocol_repetitions:
                signature.add("repetitions")
            assert tissue <= set(PUBLIC_PROPERTIES) | set(cls.properties), name
        else:
            signature |= set(inspect.signature(cls._evaluate).parameters)
        assert protocol <= signature, (name, protocol - signature)


def test_epg_base_documents_tissue_on_call_only():
    import inspect

    from blochsim import EPGModel
    from blochsim.sequence._parameters import PUBLIC_PROPERTIES

    assert not _section_fields(inspect.getdoc(EPGModel), "Parameters") & set(
        PUBLIC_PROPERTIES
    )
    expected = {
        name
        for name in PUBLIC_PROPERTIES
        if not name.startswith(("poolC_", "poolD_", "poolE_"))
    }
    # The common call belongs to SignalModel; native tissue fields are listed
    # on the model reference page, without adding them to the call signature.
    page = ROOT.joinpath("docs/api/model.md").read_text()
    assert all(f"`{name}`" in page for name in expected)


def test_public_reference_parameter_names():
    """Catch obsolete constructor/method names on the actual reference pages."""
    import inspect

    from blochsim import ClosedFormModel, EPGModel

    pages = ROOT.joinpath("docs/api").glob("*.md")
    paths = {
        name
        for page in pages
        for name in re.findall(r"\{obj\}`~?(blochsim[.\w]+)`", page.read_text())
    }
    for path in sorted(paths):
        module, name = path.rsplit(".", 1)
        obj = getattr(importlib.import_module(module), name)
        try:
            parameters = set(inspect.signature(obj).parameters)
        except (TypeError, ValueError):
            continue
        if inspect.isclass(obj):
            if issubclass(obj, EPGModel):
                parameters |= set(inspect.signature(obj.layout).parameters)
                parameters |= set(inspect.signature(EPGModel).parameters)
                if obj._protocol_repetitions:
                    parameters.add("repetitions")
            elif issubclass(obj, ClosedFormModel):
                parameters |= set(inspect.signature(obj._evaluate).parameters)
        stated = _section_fields(inspect.getdoc(obj) or "", "Parameters")
        assert stated <= parameters, (path, stated - parameters)

        if not inspect.isclass(obj):
            continue
        for method_name, target in vars(obj).items():
            if method_name.startswith("_") and method_name not in {
                "__call__",
                "__matmul__",
            }:
                continue
            if isinstance(target, (classmethod, staticmethod)):
                target = target.__func__
            if not inspect.isfunction(target):
                continue
            actual = set(inspect.signature(target).parameters)
            documented = _section_fields(inspect.getdoc(target) or "", "Parameters")
            assert documented <= actual, (path, method_name, documented - actual)
