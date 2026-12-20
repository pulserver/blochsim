"""Every public object documents its parameters and returns, with an example.

Public means listed in the ``__all__`` of the top level or of a subpackage.
A simulator's ``layout`` and ``evaluate`` are hooks the base class calls,
documented by the protocol parameters of the class.
"""

import dataclasses
import enum
import inspect

import pytest

import blochsim

PACKAGES = (
    "",
    "sequence",
    "operators",
    "magnetization",
    "models",
    "simulators",
    "estimators",
    "optim",
    "trains",
)
HOOKS = {"layout", "evaluate", "repetition_s"}


def _section(doc, name):
    return f"{name}\n{'-' * len(name)}" in doc


def _takes_arguments(obj):
    try:
        names = inspect.signature(obj).parameters
    except (TypeError, ValueError):
        return False
    return any(name not in ("self", "cls") for name in names)


def _public():
    for package in PACKAGES:
        module = getattr(blochsim, package) if package else blochsim
        for name in module.__all__:
            obj = getattr(module, name)
            if callable(obj) and not inspect.ismodule(obj):
                yield f"{module.__name__}.{name}", obj


def _methods(cls):
    simulator = issubclass(cls, blochsim.SignalModel)
    for name, member in vars(cls).items():
        if name.startswith("_") or (simulator and name in HOOKS):
            continue
        if inspect.isfunction(member) or isinstance(
            member, (staticmethod, classmethod)
        ):
            yield name, getattr(cls, name)


def _missing(obj, *, method=False):
    doc = inspect.getdoc(obj) or ""
    is_class = inspect.isclass(obj)
    is_enum = is_class and issubclass(obj, enum.Enum)
    missing = []
    if not method and not (_section(doc, "Examples") or ".. exec::" in doc):
        missing.append("Examples")
    described = _section(doc, "Parameters") or (
        dataclasses.is_dataclass(obj) and _section(doc, "Attributes")
    )
    if not is_enum and _takes_arguments(obj) and not described:
        missing.append("Parameters")
    if not is_class and not (_section(doc, "Returns") or _section(doc, "Yields")):
        missing.append("Returns")
    return missing


PUBLIC = dict(_public())


@pytest.mark.parametrize("name", sorted(PUBLIC))
def test_a_public_object_documents_parameters_returns_and_an_example(name):
    obj = PUBLIC[name]
    assert not _missing(obj), f"{name} lacks {_missing(obj)}"
    if inspect.isclass(obj) and not issubclass(obj, enum.Enum):
        for method, member in _methods(obj):
            gaps = _missing(member, method=True)
            assert not gaps, f"{name}.{method} lacks {gaps}"


ENTRY_SECTIONS = (
    "Parameters",
    "Other Parameters",
    "Returns",
    "Yields",
    "Attributes",
    "Tissue properties",
)
MAX_ENTRY_LINES = 2


def _entries(doc):
    """``(section, entry, description lines)`` for every entry of a listing section."""
    lines = doc.splitlines()
    for index, line in enumerate(lines[:-1]):
        underline = lines[index + 1].strip()
        if line.strip() not in ENTRY_SECTIONS or set(underline) != {"-"}:
            continue
        base = entry = None
        rest = lines[index + 2 :]
        for position, body in enumerate(rest):
            if not body.strip():
                continue
            indent = len(body) - len(body.lstrip())
            if base is None:
                base = indent
            following = rest[position + 1].strip() if position + 1 < len(rest) else ""
            if indent < base or (following and set(following) == {"-"}):
                break
            if indent == base:
                if entry:
                    yield entry
                entry = [line.strip(), body.strip(), 0]
            elif entry:
                entry[2] += 1
        if entry:
            yield entry


@pytest.mark.parametrize("name", sorted(PUBLIC))
def test_a_parameter_or_return_is_described_in_at_most_two_lines(name):
    obj = PUBLIC[name]
    documented = [(name, obj)]
    if inspect.isclass(obj):
        documented += [(f"{name}.{m}", member) for m, member in _methods(obj)]
    long = [
        f"{where}: {section} {entry!r} ({count} lines)"
        for where, member in documented
        for section, entry, count in _entries(inspect.getdoc(member) or "")
        if count > MAX_ENTRY_LINES
    ]
    assert not long, "\n".join(long)
