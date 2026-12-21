"""What a signal model owes, and what it is spared.

A model says three things: which properties it exposes, how it turns them into
a signal, and nothing else. Which kernel runs, how the work is cut across
memory and devices, and how derivatives are taken belong below.

Three rules earn their place here.

**A property stays as the caller gave it.** A model reaching the fused state
machine gets the terms it needs and no more, and the kernels decide that from
what was passed rather than by reducing over a buffer -- so a default widened
to the voxel count before the simulation sees it reads as a live map, and the
run pays for off-resonance, diffusion or flow it does not have. Nothing is
broadcast here except a property being differentiated, which has to be wide
enough for one directional derivative to cover every voxel.

**The caller's array library is the caller's.** Properties and sequence
arguments arrive in whatever they were written in -- NumPy, CuPy, torch -- and
are read through DLPack, over the same memory rather than a copy. The signal
goes back the same way. Everything between is torch, which is what the kernels
and the autograd graph are written against; see :mod:`blochsim.sequence._array`
for what that costs, and for the one thing it cannot carry back.

**Derivatives are taken in the mode that suits what is differentiated.** A
Bloch simulation records far more samples than it takes parameters, so a
derivative with respect to tissue is cheapest forward: ``jacobian()`` issues
one directional derivative per property and gets every voxel from each. A
derivative of a scalar cost with respect to a sequence -- the acquisition
optimization problem -- is the other way round, and is plain autograd on the
returned signal. That path is deliberately not wrapped: the engine reads which
inputs carry a gradient and picks its kernel from that, and a layer here would
only hide it.
"""

from __future__ import annotations

__all__ = ["SignalModel", "ClosedFormModel"]

import numbers
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from copy import copy as shallow_copy
from types import MappingProxyType
from typing import Any

import torch

from .._derivative import forward_mode
from ..sequence._array import arrays, as_torch, brought, is_array, like, matched, read
from ..sequence._parameters import PUBLIC_PROPERTIES

_NOTHING: Mapping[str, Any] = MappingProxyType({})


class SignalModel(ABC):
    """Interface of a signal model: declared properties and a signal.

    A subclass supplies ``properties`` and the underlying signal expression.
    :meth:`__call__` returns the signal and :meth:`jacobian` its derivative
    with respect to tissue properties.

    Parameters
    ----------
    **values : float or array-like
        Tissue properties or sequence arguments to fix, under the names
        :meth:`__call__` takes. A call overrides them.

    Attributes
    ----------
    properties : mapping
        Tissue names mapped to their defaults (``None`` for no model-specific default).
    protocol : mapping
        Protocol arguments fixed on the instance.
    tissue : mapping
        Tissue arguments fixed on the instance.

    Examples
    --------
    >>> from blochsim import SignalModel
    >>> from blochsim.models import SpinEchoModel
    >>> isinstance(SpinEchoModel(), SignalModel)
    True
    """

    properties: Mapping[str, Any] = _NOTHING
    protocol: Mapping[str, Any] = _NOTHING
    tissue: Mapping[str, Any] = _NOTHING

    def __init__(self, **values: Any) -> None:
        """Fix arguments on the model; see the class."""
        self.tissue = self._fix(
            {name: value for name, value in values.items() if name in self._accepts}
        )
        self.protocol = self._fix(
            {name: value for name, value in values.items() if name not in self._accepts}
        )

    @abstractmethod
    def _invoke(self, properties: Mapping[str, Any], **sequence: Any) -> torch.Tensor:
        """Evaluate tensors using the concrete model's implementation."""

    # -- what is fixed on the model -----------------------------------------

    @property
    def _exposes(self) -> tuple[str, ...]:
        """Names of the declared properties."""
        return tuple(self.properties)

    @property
    def _accepts(self) -> tuple[str, ...]:
        """Names of every property a call may give, the declared ones and all tissue fields."""
        return self._exposes

    def _bind(self, **values: Any) -> Any:
        """Return a copy with further arguments fixed.

        Parameters
        ----------
        **values : float or array-like
            Tissue properties or sequence arguments, under the names
            :meth:`__call__` takes. They replace earlier fixed values.

        Returns
        -------
        SignalModel
            The copy; ``self`` is unchanged.
        """
        held = shallow_copy(self)
        fixed = self._fix(values)
        held.tissue = {
            **self.tissue,
            **{name: value for name, value in fixed.items() if name in self._accepts},
        }
        held.protocol = {
            **self.protocol,
            **{
                name: value
                for name, value in fixed.items()
                if name not in self._accepts
            },
        }
        return held

    def _to(self, device: torch.device | str) -> Any:
        """Return a copy with the fixed arguments on ``device``.

        Parameters
        ----------
        device : torch.device or str
            Target device.

        Returns
        -------
        SignalModel
            The copy; ``self`` is unchanged.
        """
        moved = shallow_copy(self)
        moved.tissue = _moved(self.tissue, torch.device(device))
        moved.protocol = _moved(self.protocol, torch.device(device))
        return moved

    # -- the two derivative modes -------------------------------------------

    def __call__(
        self, *, device: str | torch.device | None = None, **values: Any
    ) -> Any:
        """Evaluate the MRI signal for the specified tissue and sequence parameters.

        For differentiable PyTorch sequence parameters, backpropagate a scalar cost
        through the output using :meth:`torch.Tensor.backward`. The EPG engine uses
        a reverse-mode adjoint, while analytic models use PyTorch autograd.

        Parameters
        ----------
        device : str or torch.device, default=None
            Device of the returned signal. By default follow the input arrays.
        **values : float or array-like
            Tissue properties and sequence arguments. Properties broadcast to
            the voxel shape; values override those fixed in ``protocol`` and ``tissue``.

        Returns
        -------
        array-like
            Signal, typically ``(*voxel_shape, samples)`` for tissue maps. Returned
            in the input array library; the model determines whether it is complex.
        """
        if "diff" in values:
            raise TypeError("use model.jacobian() to evaluate tissue derivatives")
        if "return_result" in values:
            raise TypeError("construct SimulationResult for raw ADC samples")
        if device is not None:
            values["device"] = device
        backend = self._backend(values)
        held, sequence = self._split({**self.protocol, **self.tissue, **values})
        signal = self._shaped(self._invoke(held, **sequence), self._batch(held))
        return like(signal, backend)

    def jacobian(
        self, *properties: str, device: str | torch.device | None = None, **values: Any
    ) -> Any:
        """Differentiate the signal with respect to the named tissue properties.

        Parameters
        ----------
        *properties : str
            Tissue names, in derivative-axis order. One name returns its
            derivative without a separate parameter axis.
        device : str or torch.device, default=None
            Device of the result; follows the input arrays by default.
        **values
            Protocol and tissue values, as for :meth:`__call__`.

        Returns
        -------
        array-like
            Tissue Jacobian in the input array library. The parameter axis (when
            present) precedes the sample axis, or is last for scalar signals.
        """
        if not properties:
            raise ValueError("name at least one tissue property")
        if device is not None:
            values["device"] = device
        diff = properties[0] if len(properties) == 1 else properties
        return self._jacobian(diff, **values)[1]

    def _jacobian(
        self, diff: str | Sequence[str], **values: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the signal and its derivative with respect to tissue properties.

        Uses forward-mode automatic differentiation with one tangent direction
        per requested tissue property.

        Parameters
        ----------
        diff : str or sequence of str
            Property name(s). A single name gives no parameter axis; a
            sequence stacks one before the samples.
        **values : float or array-like
            Tissue properties and sequence arguments, as for :meth:`__call__`.

        Returns
        -------
        signal, jacobian : array-like
            Signal and derivative in the input array library. For contrast series,
            the Jacobian has shape ``(*voxel_shape, [parameters,] samples)``.
            For a scalar signal per voxel, a parameter sequence adds the last axis.

        Raises
        ------
        ValueError
            If ``diff`` names something the model does not expose, or
            an input that does not participate in differentiation.
        """
        names = (diff,) if isinstance(diff, str) else tuple(diff)
        backend = self._backend(values)
        held, sequence = self._split({**self.protocol, **self.tissue, **values})
        for name in names:
            if name not in held:
                raise ValueError(
                    f"{name!r} is not among the properties this call gave "
                    f"{type(self).__name__}: {sorted(held)}. Forward mode "
                    f"differentiates a property the tissue carries; for a "
                    f"sequence argument, build a cost and call backward()."
                )
            if not torch.is_floating_point(held[name]):
                raise ValueError(f"{name!r} does not carry a derivative")
        batch = self._batch(held)

        # Only the differentiated properties are widened, and only because one
        # directional derivative has to cover every voxel. Widening the rest
        # would report them as maps and put their terms back in the kernel.
        # Broadcasting also leaves zero-stride views, which forward mode cannot
        # attach a tangent to, hence the copy.
        primals = tuple(
            held[name].expand(batch).contiguous() if batch else held[name]
            for name in names
        )
        rest = {name: value for name, value in held.items() if name not in names}

        def along(*inputs: torch.Tensor) -> torch.Tensor:
            declared = {**rest, **dict(zip(names, inputs, strict=True))}
            return self._shaped(self._invoke(declared, **sequence), batch)

        forward_mode()
        # One direction per property, batched: the signal is simulated once and
        # only the directional derivatives are taken per property.
        directions = tuple(
            torch.stack(
                [
                    torch.ones_like(value) if other == name else torch.zeros_like(value)
                    for name in names
                ]
            )
            for other, value in zip(names, primals, strict=True)
        )

        def column(*tangents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.func.jvp(along, primals, tangents)

        signal, columns = torch.func.vmap(column, out_dims=(None, 0))(*directions)
        # Scalar-per-voxel models have no trailing contrast axis.
        axis = -1 if signal.ndim == len(batch) else -2
        jacobian = columns[0] if isinstance(diff, str) else columns.movedim(0, axis)
        return like(signal, backend), like(jacobian, backend)

    @staticmethod
    def _tensors(**values: Any) -> dict[str, Any]:
        """Convert scalar and array protocol values to PyTorch tensors.

        Strings, booleans and ``None`` pass through unchanged.

        Parameters
        ----------
        **values
            Protocol values, numbers or arrays.

        Returns
        -------
        dict
            The same names, each number or array a :class:`torch.Tensor`.

        Examples
        --------
        >>> from blochsim import SignalModel
        >>> SignalModel._tensors(flip=10.0, TR=5.0, label="a")["flip"]
        tensor(10.)
        """
        return arrays(values)

    @staticmethod
    def _with_contrast_axis(
        properties: Mapping[str, Any], *sequence: Any
    ) -> dict[str, Any]:
        """Append a contrast axis to the tissue properties when needed.

        An analytic signal model should broadcast the tissue and contrast dimensions
        independently. When sequence parameters define a contrast axis, add a trailing
        singleton dimension to each tissue property. Leave the shapes unchanged when
        all sequence values are scalars.

        Parameters
        ----------
        properties : mapping
            ``{name: tensor}`` as the analytical expression receives them.
        *sequence
            The sequence values the signal is evaluated at.

        Returns
        -------
        dict
            The properties, ready to broadcast against the sequence values.

        Examples
        --------
        >>> import torch
        >>> from blochsim import SignalModel
        >>> held = SignalModel._with_contrast_axis(
        ...     {"T1": torch.tensor([800.0, 1200.0])}, torch.tensor([5.0, 10.0, 15.0])
        ... )
        >>> held["T1"].shape
        torch.Size([2, 1])
        """
        shape = torch.broadcast_shapes(*(as_torch(value).shape for value in sequence))
        if not shape:
            return dict(properties)
        return {name: value[..., None] for name, value in properties.items()}

    @staticmethod
    def _per_event(value: Any, reference: torch.Tensor) -> torch.Tensor:
        """Broadcast a scalar or validate an array of per-event values.

        Use when a sequence parameter may be specified once for the whole train or
        separately for every event. Match the shape and dtype of the reference tensor.

        Parameters
        ----------
        value : float or array-like
            One value, or one value per entry of ``reference``.
        reference : torch.Tensor
            The per-event values the result is matched to.

        Returns
        -------
        torch.Tensor
            ``value`` with the shape and dtype of ``reference``.

        Raises
        ------
        ValueError
            If ``value`` has more than one entry and its shape differs from
            ``reference``'s.

        Examples
        --------
        >>> import torch
        >>> from blochsim import SignalModel
        >>> SignalModel._per_event(180.0, torch.zeros(3))
        tensor([180., 180., 180.])
        """
        return matched(value, reference)

    # -- what a subclass does not have to write -----------------------------

    def _backend(self, values: Mapping[str, Any]) -> Any:
        """Return the array namespace the caller's own arrays belong to.

        The first tissue property carrying a buffer decides, then the first
        protocol argument; ``None`` -- a torch tensor, or nothing but plain
        numbers -- asks for no conversion.
        """
        tissue = getattr(self, "properties", {})
        first = [value for name, value in values.items() if name in tissue]
        return brought([*first, *values.values()])

    def _fix(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """Read values to hold on the model, as a call would read them.

        A declared property is read as torch here rather than at the call: one
        left as NumPy would decide the answer's array library, and the gradient
        a design loop needs does not survive the trip out of torch and back. A
        sequence argument keeps whatever it was given as, since a plain number
        carries more precision than a default-dtype tensor and a sequence's
        event times are accumulated from exactly these.
        """
        declared = set(self._exposes)
        return {
            name: as_torch(value) if name in declared or is_array(value) else value
            for name, value in values.items()
        }

    def _split(self, values: Mapping[str, Any]) -> tuple[dict, dict]:
        """Tell the property arguments from the sequence ones."""
        declared = self._accepts
        held = {name: as_torch(values[name]) for name in declared if name in values}
        sequence = {
            name: value for name, value in values.items() if name not in declared
        }
        return held, sequence

    def _batch(self, held: Mapping[str, torch.Tensor]) -> tuple[int, ...]:
        """Return the voxel shape the declared maps agree on.

        Empty when every property is a scalar, which is what makes a
        single-voxel call give one signal rather than a batch of one.
        """
        if not held:
            return ()
        return tuple(torch.broadcast_shapes(*(value.shape for value in held.values())))

    def _shaped(self, signal: torch.Tensor, batch: tuple[int, ...]) -> torch.Tensor:
        """Give the voxel axis the shape the caller's properties had."""
        voxels = 1
        for size in batch:
            voxels *= size
        if signal.ndim and signal.shape[0] == voxels:
            return signal.reshape(*batch, *signal.shape[1:])
        return signal


class ClosedFormModel(SignalModel):
    """Base class for closed-form and analytical MRI signal models.

    Parameters
    ----------
    **protocol
        Fixed protocol and tissue values; call-time arguments override them.

    Notes
    -----
    Subclasses implement :meth:`evaluate` with their analytical signal
    expression. Call the model itself to simulate with its fixed values,
    broadcasting and device handling.

    Analytical evaluation runs on the input tensor device by default. An
    explicit execution device runs the expression there and returns to the
    requested result device.

    Attributes
    ----------
    properties : mapping
        Tissue names mapped to their default values.
    protocol : mapping
        Protocol values fixed at construction.
    tissue : mapping
        Tissue properties fixed at construction.

    Examples
    --------
    >>> from blochsim import ClosedFormModel
    >>> from blochsim.models import SpinEchoModel
    >>> isinstance(SpinEchoModel(), ClosedFormModel)
    True
    """

    protocol: Mapping[str, Any] = _NOTHING
    _execution: Any = None
    _device: Any = None
    _brought: Any = None
    _setting_error = "closed-form models do not accept EPG simulation settings"
    _epg_settings = frozenset(
        {
            "states",
            "nstates",
            "repetitions",
            "record",
            "execution_device",
            "pulse",
            "shims",
            "across_slice",
            "lineshape",
            "rf_definitions",
            "crusher_dephasing_rad",
            "voxel_size_m",
            "slice_position_m",
            "resolve",
            "handlers",
            "properties",
            "tissue_defaults",
            "description",
        }
    )

    def __init__(self, **protocol: Any) -> None:
        self._brought = brought(protocol.values())
        self._no_undeclared(protocol)
        self._execution = protocol.pop("execution", None)
        device = protocol.pop("device", None)
        self._device = torch.device(device) if device is not None else None
        self.tissue = self._fix(
            {name: value for name, value in protocol.items() if name in self._accepts}
        )
        self.protocol = read(
            {
                name: value
                for name, value in protocol.items()
                if name not in self._accepts
            }
        )

    @abstractmethod
    def evaluate(self, properties: Mapping[str, Any], **sequence: Any) -> torch.Tensor:
        """Implement the analytical signal expression.

        Parameters
        ----------
        properties : mapping
            Declared tissue properties as PyTorch tensors in public units.
        **sequence
            Protocol parameters in public units, numeric values as tensors.

        Returns
        -------
        torch.Tensor
            Scalar signal or signal with trailing contrast dimensions.
        """

    @property
    def _protocol_names(self) -> tuple[str, ...]:
        """Names of the protocol parameters."""
        from inspect import Parameter, signature

        return tuple(
            name
            for name, parameter in signature(self.evaluate).parameters.items()
            if name != "properties"
            and parameter.kind not in (Parameter.VAR_KEYWORD, Parameter.VAR_POSITIONAL)
        )

    def _no_undeclared(self, values: Mapping[str, Any]) -> None:
        unknown = sorted(
            name
            for name in values
            if name in PUBLIC_PROPERTIES and name not in self._accepts
        )
        if unknown:
            raise ValueError(
                f"{type(self).__name__} does not model {unknown}; it takes {list(self._exposes)}"
            )
        if self._epg_settings & values.keys():
            raise ValueError(self._setting_error)
        execution = values.get("execution")
        if execution is None or (isinstance(execution, str) and execution == "auto"):
            return
        named = (
            (execution,)
            if isinstance(execution, (str, torch.device))
            else tuple(execution)
        )
        devices = tuple(torch.device(value) for value in named)
        if len(devices) != 1 or (
            not all(d.type == "cpu" for d in devices)
            and not all(d.type == "cuda" for d in devices)
        ):
            raise ValueError(
                "closed-form execution takes a single CUDA device or 'cpu'"
            )

    def _split(self, values: Mapping[str, Any]) -> tuple[dict, dict]:
        self._no_undeclared(values)
        supplied = {
            **{
                name: value
                for name, value in self.properties.items()
                if value is not None
            },
            **values,
        }
        held, sequence = super()._split(supplied)
        execution = sequence.pop("execution", self._execution)
        device = sequence.pop("device", self._device)
        sequence["_execution"] = execution
        sequence["_device"] = device
        return held, sequence

    def _backend(self, values: Mapping[str, Any]) -> Any:
        if any(is_array(value) for value in values.values()):
            return super()._backend(values)
        return self._brought

    def _invoke(self, properties: Mapping[str, Any], **sequence: Any) -> torch.Tensor:
        execution = sequence.pop("_execution", None)
        requested = sequence.pop("_device", None)
        inputs = (*properties.values(), *sequence.values())
        reference = next(
            (
                value.device
                for value in inputs
                if torch.is_tensor(value) and value.device.type != "cpu"
            ),
            torch.device("cpu"),
        )
        target = torch.device(requested) if requested is not None else reference
        if execution is None or execution == "auto":
            compute = target
        else:
            compute = torch.device(
                execution
                if isinstance(execution, (str, torch.device))
                else execution[0]
            )
        held = _moved(properties, compute)
        protocol = _moved(self._tensors(**read(sequence)), compute)
        return self.evaluate(held, **protocol).to(target)

    def _to(self, device: torch.device | str) -> ClosedFormModel:
        moved = super()._to(device)
        moved.protocol = _moved(self.protocol, torch.device(device))
        return moved

    def _shaped(self, signal: torch.Tensor, batch: tuple[int, ...]) -> torch.Tensor:
        return super()._shaped(signal, batch) if batch else signal


# %% private module subroutines


def _moved(values: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    """The mapping with every array in it on ``device``, the rest untouched.

    Off the host, a list or tuple of numbers arrives as the tensor
    :func:`as_torch` makes of it; on the host it stays as the caller wrote it.
    """
    return {name: _on(value, device) for name, value in values.items()}


def _on(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    numbers_given = (
        isinstance(value, (list, tuple))
        and len(value) > 0
        and all(isinstance(entry, numbers.Real) for entry in value)
    )
    if numbers_given and device.type != "cpu":
        return as_torch(value).to(device)
    return value
