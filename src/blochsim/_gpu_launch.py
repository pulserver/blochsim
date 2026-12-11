"""Launching the compiled GPU kernels from the tensors a simulation holds.

A kernel is named and indexed with its grid, then called with its arguments in
the order its signature lists them, positionally or by name. Tensors on a card
are queued on PyTorch's current stream for that card; tensors on the host run
the same kernel source compiled for the host, one program at a time, which is
how the kernels are checked without a card.
"""

from __future__ import annotations

__all__: list[str] = []

import importlib
import importlib.util
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from importlib import metadata
from typing import Any

import torch


def next_power_of_2(value: int) -> int:
    """The smallest power of two no less than ``value``."""
    return 1 if value <= 1 else 1 << (int(value) - 1).bit_length()


def cdiv(numerator: int, denominator: int) -> int:
    """``numerator / denominator`` rounded up."""
    return -(-int(numerator) // int(denominator))


# The CUDA major versions a blochsim-cudaNN package is built for (src/cuda/).
CUDA_MAJORS = (11, 12, 13)


class CudaBuildMismatch(ImportError):
    """A CUDA build is installed, but not the one this torch and this blochsim load."""


def _installed(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _cuda_module() -> Any:
    """The card's module: the CUDA build for torch's CUDA major version.

    ``blochsim[cu11]``, ``blochsim[cu12]`` and ``blochsim[cu13]`` install it as a package of its
    own. Where none is installed, a build from source keeps it beside the
    package. A build for another CUDA major version, or from another release,
    is refused by name rather than loaded.
    """
    builds = [
        major
        for major in CUDA_MAJORS
        if importlib.util.find_spec(f"blochsim_cuda{major}") is not None
    ]
    if not builds:
        from blochsim import _gpu

        return _gpu
    major = (
        max(builds)
        if torch.version.cuda is None
        else int(torch.version.cuda.split(".")[0])
    )
    if major not in builds:
        names = ", ".join(f"blochsim-cuda{m}" for m in builds)
        raise CudaBuildMismatch(
            f"blochsim: torch is built for CUDA {torch.version.cuda}, and the CUDA "
            f"build installed is {names}; install blochsim[cu{major}]."
        )
    release, built = (
        _installed(name) for name in ("blochsim", f"blochsim-cuda{major}")
    )
    if built != release:
        raise CudaBuildMismatch(
            f"blochsim: blochsim {release} is installed with blochsim-cuda{major} "
            f"{built}, whose kernels are another release's; install "
            f"blochsim[cu{major}]=={release}."
        )
    return importlib.import_module(f"blochsim_cuda{major}._gpu")


@cache
def _module(device_type: str) -> Any:
    if device_type == "cuda":
        return _cuda_module()
    from blochsim import _gpu_host

    return _gpu_host


@cache
def _entry(name: str) -> tuple[tuple[str, ...], str, int]:
    params, kinds, lanes = _module("cuda" if available() else "cpu").kernels()[name]
    return tuple(params.split(",")), kinds, lanes


def _signature(name: str) -> tuple[tuple[str, ...], str]:
    names, kinds, _ = _entry(name)
    return names, kinds


@cache
def available() -> bool:
    """Whether this installation carries the kernels compiled for a card.

    Raises
    ------
    CudaBuildMismatch
        A CUDA build is installed for another CUDA major version than torch's,
        or from another release than this blochsim.
    """
    try:
        _module("cuda")
    except CudaBuildMismatch:
        raise
    except ImportError:
        return False
    return True


def layout_launches() -> int:
    """How many launches on a card have run a kernel written for its layout."""
    return _module("cuda").layout_launches() if available() else 0


def pooled_layout_floats(
    problems: int, event_count: int, n: int, m: int, width: int, dual: bool
) -> int | None:
    """The floats the many-pool adjoint's layout takes, or None where it does not run.

    A launch the layout takes records nothing first: the adjoint keeps its own
    checkpoints in the buffer it is given.
    """
    if not available():
        return None
    floats = _module("cuda").pooled_layout_floats(
        problems, event_count, n, m, width, dual
    )
    return None if floats < 0 else floats


@contextmanager
def generic_kernels() -> Iterator[None]:
    """Run every launch inside on the tile kernels rather than on its layout."""
    if not available():
        yield
        return
    module = _module("cuda")
    layouts = module.use_layouts(False)
    try:
        yield
    finally:
        module.use_layouts(layouts)


class Kernel:
    """A compiled kernel, launched as ``kernel[grid](*arguments)``."""

    def __init__(self, name: str) -> None:
        self.name = name

    @property
    def lanes(self) -> int:
        """Rows of a program's y axis each thread holds on a card."""
        return _entry(self.name)[2]

    def __getitem__(self, grid: tuple[int, ...]) -> Any:
        def run(*args: Any, **kwargs: Any) -> None:
            self.launch(tuple(int(count) for count in grid), args, kwargs)

        return run

    def launch(
        self, grid: tuple[int, ...], args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        names, kinds = _signature(self.name)
        values = list(args)
        for name in names[len(args) :]:
            if name not in kwargs:
                raise TypeError(f"{self.name} is missing argument {name!r}")
            values.append(kwargs[name])
        device = None
        packed: list[int | float] = []
        for name, kind, value in zip(names, kinds, values, strict=True):
            if value is None or (kind == "p" and isinstance(value, int)):
                # An argument the launch leaves out, which the kernel never reads.
                packed.append(0)
                continue
            if kind == "p":
                if not isinstance(value, torch.Tensor):
                    raise TypeError(f"{self.name}: {name} must be a tensor")
                if device is None:
                    device = value.device
                elif value.device != device:
                    raise ValueError(
                        f"{self.name}: {name} is on {value.device}, not {device}"
                    )
                packed.append(value.data_ptr())
            elif kind == "f":
                packed.append(float(value))
            else:
                packed.append(int(value))
        if device is None or device.type == "cpu":
            _module("cpu").launch(self.name, grid, tuple(packed))
            return
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        stream = torch.cuda.current_stream(device).cuda_stream
        _module("cuda").launch(self.name, grid, tuple(packed), index, stream)
