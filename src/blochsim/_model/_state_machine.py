"""What the spins are, and what each kind of event does to them.

A :class:`~blochsim.SignalModel` declares tissue properties, event handlers
and the order of its events. A handler decides whether an excitation is ideal
or integrated from a waveform, or whether a readout is followed by an
unbalanced gradient, ideal spoiling, or nothing.

Splitting them is what lets one be changed without the other. The MRF timing
with a selective excitation, or a refocused train whose readout spoils rather
than winds, is an assignment rather than a new model.

**The handlers are resolved before a description exists.** A simulator binds
each slot when it is constructed; what a protocol then produces is an ordinary
:class:`~blochsim.sequence.SequenceDescription`, whose events carry their own
action word. From there the path is the fused one -- packing, the feature
mask, the real-subspace verdict, offload and sharding -- and nothing consults
an operator slot again. There is no interpretation at run time and none per
event.

Three vocabularies name a pulse along that path, and they are not the same
vocabulary at three sizes. ``EventHandlers`` has one slot per role a
sequence is written in terms of, and its values are operator classes, read
only while a description is being assembled. Each factory emits events tagged
with an :class:`~blochsim.sequence.RfUse`, which is what a Pulseq file
carries, and with an :class:`~blochsim.sequence.EventAction`, which is the bit
field the kernels read. The three do not line up one to one and are not meant
to: the ``EventHandlers.saturation`` slot plays a pulse tagged
``RfUse.EXCITATION``, because what the scanner is told about a pulse and what
role the sequence gives it are separate questions.
"""

from __future__ import annotations

__all__ = [
    "SignalModel",
    "EventHandlers",
]

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from copy import copy as shallow_copy
from dataclasses import replace
from types import MappingProxyType
from typing import Any

import torch

from .._execution import without_policy
from ..operators import Operator, Wait
from ..sequence import (
    EpgEngine,
    EventType,
    RfDefinition,
    RfUse,
    SequenceDescription,
    SequenceEvent,
    ShimDefinition,
    TissueProperties,
    execution_device,
    ideal_rf_definition,
)
from ..sequence._accelerators import event_offsets
from ..sequence._array import arrays, as_torch, brought, is_array, matched, read
from ..sequence._event_handlers import EventHandlers
from ..sequence._lineshape import absorption_mode
from ..sequence._operators import _arrange_operators, _CustomOperator, _NativeOperator
from ..sequence._parameters import PROPERTY_NAMES, PUBLIC_PROPERTIES
from ..sequence._simulation import RecordMode, target_device
from ..sequence._transition import across_the_slice
from ._binding import Packing, bind, run_key
from ._signal import _moved, _SignalModel

_EMPTY: Mapping[str, Any] = MappingProxyType({})

# Stands for a setting the caller did not name, so that the class body is
# what decides -- None being a value several of them take.
_UNSET: Any = object()

# What a caller may name that describes the run rather than the sequence, at
# the constructor, on bind() or at the call, each spelled the same in all
# three. Two are not held under the name they arrive by: "device" belongs to
# one launch, and "pulse" is substituted into the physics.
RUN_SETTINGS = (
    "states",
    "repetitions",
    "record",
    "device",
    "execution",
    "execution_device",
    "pulse",
    "shims",
    "across_slice",
    "lineshape",
)

# The raster :class:`~blochsim.sequence.EpgEngine` reads a pulse's shape on,
# named here because a packing resolved against one is not valid against
# another.
_RF_RASTER_TIME_S = 1e-6


def realised(
    description: SequenceDescription, handlers: EventHandlers
) -> SequenceDescription:
    """An arriving event stream, re-emitted through a model's own handlers.

    The transport carries RF pulses and ADC windows and no gradients, so a
    description that arrives says what was played and not how the sequence
    dephased between one event and the next. That belongs to the sequence
    family rather than to the stream, and it is what the handlers hold: a
    refocusing pulse brings its crusher pair, an unbalanced sample winds an
    order after it, a spoiled one discards the transverse states.

    So each event is played back through the operator its kind and its RF use
    name, at the timestamp it arrived with. A gradient hangs off a pulse or a
    sample, which is what the wire carries; one standing on its own -- the
    spoiler of a preparation written by hand -- has no handler to reinstate it
    and does not survive, because an arriving stream could not have held it
    either. A pulse whose use is one the
    handlers have no reading for -- a preparation, or an untagged one -- is
    emitted as it stands, with no gradient behaviour added, since guessing one
    is how a stream comes back as the wrong sequence.
    """
    parts = _imported_operators(description, handlers)
    if not parts:
        return description
    events, _played_s = _arrange_operators(*parts)
    return replace(description, events=events)


def _imported_operators(
    description: SequenceDescription, handlers: EventHandlers
) -> list:
    """Instantiate operators from the model's declared event roles."""
    parts: list[tuple[Any, Any]] = []
    offsets = event_offsets(description)
    for event, offset in zip(description.events, offsets, strict=True):
        when = float(event.timestamp_us) * 1e-6
        if event.type is EventType.RF:
            parts.append((when, _rf_operator(event, handlers, offset)))
        elif event.type is EventType.ADC:
            parts.append((when, _adc_operator(event, handlers)))
        elif event.type is EventType.WAIT and handlers.wait is not Wait:
            if event.block_duration_us is None:
                raise ValueError(
                    "the imported wait has no Pulseq block duration; cannot apply a custom wait handler"
                )
            parts.append(
                (when, handlers.wait(duration_s=event.block_duration_us * 1e-6))
            )
    return parts


#: The engine's spelling for a setting this layer takes under another name.
_RENAMED = MappingProxyType({"nstates": "states"})


def _no_renamed(values: Mapping[str, Any]) -> None:
    """Refuse a run setting under the name the engine takes it by.

    Held quietly instead, it would become a protocol argument and reach a
    layout that has no parameter for it -- or a closed form that ignores it,
    and answers with the wrong number of orders.
    """
    for given in _RENAMED.keys() & values.keys():
        raise TypeError(
            f"{given!r} is EpgEngine's name for this setting; a simulator "
            f"takes it as {_RENAMED[given]!r}, on the constructor, on bind() "
            f"or at the call"
        )


def _named(given: Any, declared: Any) -> Any:
    """The value the caller named, or the one the class body declares."""
    return declared if given is _UNSET else given


def _adc_operator(event: SequenceEvent, handlers: EventHandlers) -> Operator:
    """Interpret an ADC with the acquisition's declared readout handler."""
    return handlers.readout(
        phase_rad=event.adc_phase_rad, role=event.adc_role, is_echo=event.is_echo
    )


def _rf_operator(
    event: SequenceEvent, handlers: EventHandlers, offset_hz: float
) -> Operator:
    """Interpret an RF role, preserving an event with no assigned handler."""
    use = event.rf_use
    handler = {
        RfUse.EXCITATION: handlers.excitation,
        RfUse.REFOCUSING: handlers.refocusing,
        RfUse.INVERSION: handlers.inversion,
        RfUse.SATURATION: handlers.saturation,
        RfUse.PREPARATION: handlers.preparation,
        RfUse.OTHER: handlers.other,
        RfUse.UNKNOWN: handlers.unknown,
    }[use]
    if handler is None:
        return _NativeOperator(
            lambda start_s: (replace(event, timestamp_us=start_s * 1e6),)
        )
    # The saturation factory uses an offset relative to the voxel; the other
    # RF factories receive the same quantity under their frequency argument.
    frequency = {"offset_hz" if use is RfUse.SATURATION else "frequency_hz": offset_hz}
    return handler(
        flip_rad=event.rf_amplitude_hz,
        phase_rad=event.rf_phase_rad,
        definition_id=event.rf_definition_id,
        shim_id=event.rf_shim_id,
        **frequency,
    )


def _carries_a_gradient(*values: Mapping[str, Any]) -> bool:
    """Whether any tensor among the arguments is tracked by autograd.

    A design loop differentiates a small problem many times over; moving it
    between devices on every step would cost more than it computes.
    """
    return any(
        isinstance(value, torch.Tensor) and value.requires_grad
        for mapping in values
        for value in mapping.values()
    )


def replace_pulse(simulator: SignalModel, pulse: RfDefinition) -> SignalModel:
    """Return a copy of the signal model with the supplied RF waveform definition.

    Built-in operators reference RF definition 0; replacing it changes the
    waveform used by those operators.
    """
    held = shallow_copy(simulator)
    held.rf_definitions = {**simulator.rf_definitions, 0: replace(pulse, id=0)}
    held._packing = None
    held._refused = ()
    if simulator._described is not None:
        held._described = replace(
            simulator._described, rf_definitions=held.rf_definitions
        )
    return held


def _fields(
    properties: Mapping[str, str | None] | Sequence[str],
) -> dict[str, str | None]:
    """Map public tissue names onto the native fields."""
    declared = (
        dict(properties)
        if isinstance(properties, Mapping)
        else {name: PUBLIC_PROPERTIES.get(name) for name in properties}
    )
    return {**PUBLIC_PROPERTIES, **declared}


class SignalModel(_SignalModel):
    """Base class for MRI signal models.

    A subclass defines the tissue properties and either implements
    :meth:`~blochsim.SignalModel.layout` to construct a repetition of the sequence
    using EPG operators, or implements :meth:`evaluate` for an analytic signal
    model. :meth:`__call__` evaluates the signal and :meth:`jacobian` also returns
    its derivatives with respect to specified tissue properties.

    Class attributes:

    - ``properties``: public tissue parameter names, as strings or an explicit
      name-to-native-field mapping. Analytic models may use arbitrary names.
    - ``tissue_defaults``: optional defaults keyed by public tissue names.
    - ``handlers``: an :class:`~blochsim.EventHandlers` policy.
      Declare the operator class for each event role.
    - ``rf_definitions``: RF waveforms by ID. The default is an ideal hard pulse.

    Pass protocol parameters, tissue properties and simulation settings to the
    constructor to reuse them across simulations. Values passed to a simulation
    call take precedence. Subclasses document their protocol parameters and
    can override the common simulation defaults below. The tissue properties and
    run settings listed here mainly describe the EPG engine. For an analytic
    model, consult the specific subclass: closed-form-only models reject
    undeclared tissue properties.

    Imported acquisitions record all ADC events with their imported phases by default,
    and infer the EPG order count from the events.

    Parameters
    ----------
    description : SequenceDescription, default=None
        Imported acquisition, interpreted through the concrete model’s handlers
        instead of evaluating its layout.
    **protocol : float or array-like
        Protocol parameters and tissue properties to fix. NumPy, CuPy or torch;
        the returned signal uses the same array library.
    properties : sequence or mapping, default=None
        Override the class's property declaration.
    tissue_defaults : mapping, default=None
        Override the class's tissue defaults by public name.
    rf_definitions : mapping, default=None
        Override RF definitions by ID.
    states : int, default=None
        Number of EPG configuration orders retained. ``None`` uses the subclass
        default, or determines the count from the dephasing actions.
    repetitions : int or "auto", default=None
        Number of repetitions to simulate, recording the final one; ``None`` uses
        the subclass default and ``"auto"`` estimates the steady state.
    record : {"all", "acquired", "echo"}, default="all"
        Select all ADC events, acquired events only, or events flagged as echoes.
    execution : str, torch.device or sequence of device, default=None
        ``"auto"`` (``None``), ``"cpu"`` or CUDA device(s). Automatic execution
        can distribute large batches over GPUs and returns to the input device.
    pulse : RfDefinition, default=None
        RF waveform replacing the ideal hard pulse (definition 0) used by the
        built-in handlers.
    shims : mapping, default=None
        Transmit shims by ID (see :class:`~blochsim.sequence.ShimDefinition`).
        Without a shim, the default is a single transmit channel.
    across_slice : int or ExactSliceProfile, default=None
        Number of positions, or an :class:`~blochsim.sequence.ExactSliceProfile`.
        ``None`` evaluates the slice centre.
    resolve : bool, default=True
        Reuse the packed event structure across calls that change only
        values. ``False`` rebuilds it every call.
    crusher_dephasing_rad : float, default=0.0
        Dephasing of the unbalanced gradient across one voxel, in rad.
    voxel_size_m : float, default=None
        Voxel size along the unbalanced gradient, in m.
    slice_position_m : float, default=None
        Voxel position along the slice-select axis, in m, where off-slice pulses
        saturate the semisolid pool. ``None`` is the first excited slice.
    lineshape : {"carrier", "spectral"}, default="carrier"
        Evaluate semisolid absorption at the RF carrier or integrate it over
        the power spectrum of a shaped pulse (``"spectral"``).

    Other Parameters
    ----------------
    T1, T2 : float or array-like
        Longitudinal and transverse relaxation times, in ms.
    M0 : float or array-like, default=1.0
        Equilibrium magnetization.
    B1 : float or array-like, default=1.0
        Transmit field, as a fraction of the nominal flip angle.
    B1phase : float or array-like, default=0.0
        Transmit phase, in rad.
    B0 : float or array-like, default=0.0
        Off-resonance, in Hz.
    T2prime : float or array-like, default=inf
        Reversible dephasing time, in ms.
    inv_efficiency : float or array-like, default=1.0
        Fraction of a perfect inversion achieved by an inversion pulse.
    D : float or array-like, default=0.0
        Apparent diffusion coefficient, in um^2/ms.
    v : float or array-like, default=0.0
        Velocity along the unbalanced gradient, in m/s.
    bound_fraction, bound_exchange, bound_T1 : float or array-like
        Semisolid pool for magnetization transfer: fraction, exchange rate
        in Hz and T1 in ms. A zero fraction leaves the pool out.
    bound_T2 : float, default=0.012
        Transverse relaxation time of the semisolid pool, in ms, which sets
        the width of its super-Lorentzian lineshape. One value per run.
    poolB_fraction, poolB_exchange, poolB_T1, poolB_T2, poolB_shift : float or array-like
        A second exchanging water pool: fraction, exchange rate in Hz, T1 and
        T2 in ms, chemical shift in Hz. Pools C to E take ``poolC_*`` to ``poolE_*``.

    Attributes
    ----------
    protocol : mapping
        Protocol parameters fixed by the constructor, as torch tensors.

    Examples
    --------
    A spoiled gradient echo, one excitation and one readout per repetition:

    >>> import math
    >>> from blochsim import SignalModel
    >>> from blochsim import EventHandlers
    >>> from blochsim.operators import Excitation, SampleThenSpoil, SequenceOperator
    >>> class SpoiledGRE(SignalModel):
    ...     properties = {"T1": "t1_ms", "T2": "t2_ms"}
    ...     handlers = EventHandlers(excitation=Excitation, readout=SampleThenSpoil)
    ...
    ...     def layout(self, *, flip, TR, TE):
    ...         pulse = self.handlers.excitation(math.radians(flip))
    ...         sample = self.handlers.readout(duration_s=(TR - TE) * 1e-3)
    ...         return [SequenceOperator(pulse, (1e-3 * TE, sample), duration_s=1e-3 * TR)]
    >>> sequence = SpoiledGRE(flip=10.0, TR=10.0, TE=4.0, repetitions=200)
    >>> sequence(T1=1000.0, T2=80.0).shape
    torch.Size([1])
    """

    handlers: EventHandlers = EventHandlers()
    _import_requires_handlers: bool = False
    tissue_defaults: Mapping[str, Any] = _EMPTY
    rf_definitions: Mapping[int, RfDefinition] = MappingProxyType(
        {0: ideal_rf_definition()}
    )
    states: int | None = None
    # How many playings a sequence needs to reach the state a scanner plays it
    # in. One is the transient from equilibrium, which is what a scanner plays
    # once and never again; a sequence whose own physics says otherwise
    # overrides this.
    repetitions: int = 1
    record: RecordMode = "all"
    execution: str | torch.device | Sequence[Any] | None = None
    across_slice: Any = None
    crusher_dephasing_rad: float = 0.0
    voxel_size_m: float | None = None
    slice_position_m: float | None = None
    lineshape: str = "carrier"
    # The constant every recorded sample is multiplied by: the receiver phase
    # that puts a sequence's signal on the axis its readers expect.
    receiver: complex = 1.0

    # Every attribute the constructor sets has a value here as well, so a
    # closed form that writes an __init__ of its own -- taking the two blocks
    # it concatenates, say -- still can be called without chaining to
    # this one. What such a subclass declares in its class body is then the
    # whole of what it is.
    protocol: Mapping[str, Any] = _EMPTY
    shims: Mapping[int, ShimDefinition] = MappingProxyType({})
    _brought: Any = None
    _described: SequenceDescription | None = None
    _imported_parts: list | None = None
    _packing: Packing | None = None
    _refused: Sequence[Any] = ()
    _resolving: bool = True

    def __new__(cls, *args: Any, **kwargs: Any) -> SignalModel:
        """Refuse to instantiate :class:`~blochsim.SignalModel` itself."""
        if cls is SignalModel:
            raise TypeError(
                "SignalModel is what a sequence is written against, not a "
                "sequence: subclass it and implement layout() for a train of "
                "events, or evaluate() for a closed form"
            )
        return super().__new__(cls)

    def __init__(
        self,
        description: SequenceDescription | None = None,
        *,
        properties: Mapping[str, str | None] | Sequence[str] | None = None,
        tissue_defaults: Mapping[str, Any] | None = None,
        rf_definitions: Mapping[int, RfDefinition] | None = None,
        states: int | None = None,
        repetitions: int | str | None = None,
        record: RecordMode = _UNSET,
        execution: str | torch.device | Sequence[Any] | None = _UNSET,
        pulse: RfDefinition | None = None,
        shims: Mapping[int, ShimDefinition] | None = None,
        across_slice: Any = _UNSET,
        resolve: bool = True,
        crusher_dephasing_rad: float = _UNSET,
        voxel_size_m: float | None = _UNSET,
        slice_position_m: float | None = _UNSET,
        lineshape: str = _UNSET,
        **protocol: Any,
    ) -> None:
        """Fix the protocol, tissue properties and run settings; see the class."""
        _no_renamed(protocol)
        if "handlers" in protocol:
            raise TypeError("declare handlers on the concrete model class")
        if description is not None:
            if not isinstance(description, SequenceDescription):
                raise TypeError("description must be a SequenceDescription")
            if (
                type(self).evaluate is not SignalModel.evaluate
                and not self._plays_events
            ):
                raise TypeError(
                    "an analytic model does not interpret acquisition events"
                )
            if self._import_requires_handlers:
                # The nearest declaration determines whether a model has supplied
                # a policy for interpreting the imported event roles.
                owner = next(
                    cls for cls in type(self).__mro__ if "handlers" in cls.__dict__
                )
                required = next(
                    cls
                    for cls in type(self).__mro__
                    if "_import_requires_handlers" in cls.__dict__
                )
                if owner is required or not issubclass(owner, required):
                    raise ValueError(
                        f"{type(self).__name__} has protocol-dependent gradient actions; declare handlers on a concrete subclass"
                    )
            rf_definitions = {**description.rf_definitions, **(rf_definitions or {})}
            if slice_position_m is not _UNSET and slice_position_m is not None:
                description = replace(description, slice_position_m=slice_position_m)
            # Imported ADC phases and event actions define the acquisition.
            # Synthetic-layout normalization and post-processing do not apply.
            self.receiver = 1.0
            record = _named(record, "all")
        self._described = description
        declared = self.properties if properties is None else properties
        self.properties = (
            dict(declared) if isinstance(declared, Mapping) else tuple(declared)
        )
        self.tissue_defaults = dict(
            self.tissue_defaults if tissue_defaults is None else tissue_defaults
        )
        self.rf_definitions = dict(
            self.rf_definitions if rf_definitions is None else rf_definitions
        )
        if pulse is not None:
            self.rf_definitions[0] = replace(pulse, id=0)
        self.states = (
            states
            if states is not None or description is not None
            else type(self).states
        )
        self.repetitions = (
            repetitions if repetitions is not None else type(self).repetitions
        )
        # Each falls back to what the class body says, which is where a
        # sequence that always records one shot or always spans one slice
        # states it once rather than in a constructor of its own.
        self.record = _named(record, type(self).record)
        self.execution = _named(execution, type(self).execution)
        self.crusher_dephasing_rad = _named(
            crusher_dephasing_rad, type(self).crusher_dephasing_rad
        )
        self.voxel_size_m = _named(voxel_size_m, type(self).voxel_size_m)
        self.slice_position_m = _named(slice_position_m, type(self).slice_position_m)
        self.lineshape = absorption_mode(_named(lineshape, type(self).lineshape))
        self.shims = dict(shims) if shims else {}
        self.across_slice = across_the_slice(
            _named(across_slice, type(self).across_slice)
        )
        self._resolving = bool(resolve)
        self._packing = None
        self._refused = ()
        # Read once, so a layout can be written in torch whatever the caller
        # brought, and so the answer knows where to go back to.
        self._brought = brought(protocol.values())
        # Split the way a call is split, so the constructor takes exactly what
        # the model call takes and fixes it.
        self._no_undeclared(protocol)
        declared = set(self.accepts)
        self.bound = self._fix(
            {name: value for name, value in protocol.items() if name in declared}
        )
        self.protocol = read(
            {
                name: value
                for name, value in protocol.items()
                if name not in declared and name not in RUN_SETTINGS
            }
        )
        self._imported_parts = None
        if description is not None:
            description = replace(description, rf_definitions=self.rf_definitions)
            parts = _imported_operators(description, self.handlers)
            try:
                events, _ = _arrange_operators(*parts)
            except _CustomOperator:
                self._imported_parts = parts
                self._described = description
            else:
                self._described = (
                    replace(description, events=events) if parts else description
                )

    def bind(self, **values: Any) -> SignalModel:
        """Return a copy with updated bound arguments.

        Parameters
        ----------
        **values
            Tissue properties, protocol parameters and simulation settings. New values
            override those already bound, using the same names as :meth:`__call__`.

        Returns
        -------
        SignalModel
            The copy; ``self`` is unchanged.
        """
        _no_renamed(values)
        settings = {name: values.pop(name) for name in RUN_SETTINGS if name in values}
        held = super().bind(**values)
        pulse = settings.pop("pulse", None)
        if pulse is not None:
            held = replace_pulse(held, pulse)
        if "across_slice" in settings:
            held.across_slice = across_the_slice(settings.pop("across_slice"))
        if "lineshape" in settings:
            held.lineshape = absorption_mode(settings.pop("lineshape"))
        for name, value in settings.items():
            setattr(held, name, value)
        return held

    def _tissue(
        self, properties: Mapping[str, Any], *, custom: bool = False
    ) -> TissueProperties:
        """Resolve public tissue values to their engine fields."""
        fields = _fields(self.properties)
        unknown = set(fields.values()) - set(PROPERTY_NAMES) - {None}
        if unknown:
            raise ValueError(f"unknown tissue: {sorted(unknown)}")
        if not custom and (
            self._described is not None or type(self).evaluate is SignalModel.evaluate
        ):
            unhandled = [name for name in self.properties if fields[name] is None]
            if unhandled:
                raise ValueError(
                    f"unknown tissue: {unhandled}; map them to engine fields or implement evaluate()"
                )
        values = {}
        for name, value in self.tissue_defaults.items():
            target = fields.get(name)
            if target is None:
                if custom and name in self.properties:
                    continue
                raise ValueError(f"unknown tissue default: {name!r}")
            values[target] = value
        supplied = {}
        for name, value in properties.items():
            target = fields.get(name)
            if target is not None:
                if target in supplied:
                    raise ValueError(
                        f"multiple aliases supplied for tissue field {target!r}"
                    )
                supplied[target] = value
        return TissueProperties(**{**values, **supplied})

    def _invoke(self, properties: Mapping[str, Any], **sequence: Any) -> torch.Tensor:
        if self._described is not None:
            return SignalModel.evaluate(self, properties, **sequence)
        if self._plays_events:
            return self.evaluate(properties, **sequence)
        return self.evaluate(properties, **self.tensors(**self.played(**sequence)))

    @staticmethod
    def tensors(**values: Any) -> dict[str, Any]:
        """Convert scalar and array protocol values to PyTorch tensors.

        Analytic implementations of :meth:`evaluate` can use this to convert
        protocol values from :meth:`played`. Strings, booleans and ``None`` pass
        through unchanged.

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
        >>> SignalModel.tensors(flip=10.0, TR=5.0, label="a")["flip"]
        tensor(10.)
        """
        return arrays(values)

    @staticmethod
    def with_contrast_axis(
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
            ``{name: tensor}`` as :meth:`evaluate` receives them.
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
        >>> held = SignalModel.with_contrast_axis(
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
    def per_event(value: Any, reference: torch.Tensor) -> torch.Tensor:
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
        >>> SignalModel.per_event(180.0, torch.zeros(3))
        tensor([180., 180., 180.])
        """
        return matched(value, reference)

    @property
    def variables(self) -> tuple[str, ...]:
        """Names of the accepted sequence parameters.

        Derived from :meth:`~blochsim.SignalModel.layout` for event-based models,
        or from the analytical signal function’s signature.
        """
        from inspect import Parameter, signature

        written = self.layout if self._plays_events else self.evaluate
        if (
            type(self).layout is SignalModel.layout
            and type(self).describe is not SignalModel.describe
        ):
            written = self.describe
        return tuple(
            name
            for name, parameter in signature(written).parameters.items()
            if name != "properties"
            and parameter.kind not in (Parameter.VAR_KEYWORD, Parameter.VAR_POSITIONAL)
        )

    @property
    def accepts(self) -> tuple[str, ...]:
        """Names of the accepted tissue parameters.

        Event-based models accept the full set of EPG tissue parameters.
        Analytical models accept only their declared tissue parameters.
        """
        return super().accepts if self._plays_events else self.exposes

    @property
    def _plays_events(self) -> bool:
        return (
            type(self).layout is not SignalModel.layout
            or type(self).describe is not SignalModel.describe
            or getattr(self, "_described", None) is not None
        )

    def to(self, device: torch.device | str) -> SignalModel:
        """Return a copy with its protocol and fixed properties on ``device``.

        Parameters
        ----------
        device : torch.device or str
            Target device.

        Returns
        -------
        SignalModel
            The copy; ``self`` is unchanged.
        """
        moved = super().to(device)
        moved.protocol = _moved(moved.protocol, torch.device(device))
        # Whatever was resolved was resolved somewhere else, and holds tensors
        # that live there.
        moved._packing = None
        moved._refused = ()
        return moved

    def _structure(
        self,
        played: Mapping[str, Any],
        tissue: TissueProperties,
        *,
        repetitions: int | str,
        record: str,
        device: Any,
        across_slice: Any = None,
    ) -> tuple[SequenceDescription, Any]:
        """The description to run, and its events already packed if they are."""
        if not self._resolving or self._described is not None:
            return self.describe(**played), None
        if across_slice is not None:
            # A packing holds the event stream and not the table a pulse is
            # integrated over, so a profiled run walks the description instead
            # of rebinding onto a packing that has no table in it.
            return self.describe(**played), None
        if not isinstance(repetitions, int):
            # How many playings a settled run takes is decided against the
            # tissue it is given, so there is no one packing to hold fixed.
            return self.describe(**played), None
        where = target_device(tissue, device)
        settings = {
            "repetitions": repetitions,
            "record": record,
            "rf_raster_time_s": self.rf_raster_time_s,
        }
        key = run_key(played, device=where, **settings)
        if self._packing is not None and self._packing.matches(key):
            return self._packing.description, self._packing.pack(played)
        if any(key == refused for refused in self._refused):
            return self.describe(**played), None
        packing = bind(self, played, device=where, **settings)
        if packing is None:
            self._refused = (*self._refused, key)
            return self.describe(**played), None
        self._packing = packing
        return packing.description, packing.pack(played)

    def _split(self, values: Mapping[str, Any]) -> tuple[dict, dict]:
        """Tell the property arguments from the sequence ones.

        The protocol the constructor fixed joins the sequence arguments here,
        so a closed form reads everything it was written with from what it is
        handed, whichever side gave it. A call naming one again wins.
        """
        _no_renamed(values)
        self._no_undeclared(values)
        if not self._plays_events:
            values = {**self.tissue_defaults, **values}
        held, sequence = super()._split(values)
        return held, {**self.protocol, **sequence}

    def _no_undeclared(self, values: Mapping[str, Any]) -> None:
        """Refuse undeclared tissue properties or instance-level handlers."""
        if "handlers" in values:
            raise TypeError("declare handlers on the concrete model class")
        unknown = sorted(
            name
            for name in values
            if name in PUBLIC_PROPERTIES and name not in self.accepts
        )
        if unknown:
            raise ValueError(
                f"{type(self).__name__} does not model {unknown}; it takes "
                f"{list(self.exposes)}"
            )

    def _backend(self, values: Mapping[str, Any]) -> Any:
        """Return the caller's array library, from the call or the constructor.

        A call carrying arrays of its own decides, even when they are torch --
        the tissue is what the answer is about. Only a call with no arrays at
        all falls back to what the simulator was built from.
        """
        if any(is_array(value) for value in values.values()):
            return super()._backend(values)
        return self._brought

    # -- what a protocol says -----------------------------------------------

    def layout(self, **protocol: Any) -> Sequence[Operator | tuple[Any, Operator]]:
        """Construct the sequence modules for one repetition.

        A bare module starts at the end of the preceding module; an
        ``(offset_s, module)`` pair instead places it at an explicit time in seconds
        relative to the start of the repetition. Subclasses specify the protocol as
        keyword-only parameters, in public units (ms and degrees), on this method
        and document them on the class.

        Parameters
        ----------
        **protocol
            The arguments named by :attr:`variables`.

        Returns
        -------
        sequence of Operator or (float, Operator)
            Operators from the model's ``handlers``.

        Raises
        ------
        NotImplementedError
            If the subclass implements neither this nor :meth:`describe`.
        """
        raise NotImplementedError(
            f"{type(self).__name__} implements neither layout() nor describe()"
        )

    def repetition_s(self, played_s: Any, **protocol: Any) -> Any:
        """Return the duration of one repetition in seconds.

        Defaults to ``played_s``, the span the layout covers. Override when
        the repetition time exceeds it.

        Parameters
        ----------
        played_s : float or torch.Tensor
            Span covered by the layout, in seconds.
        **protocol
            The arguments of :meth:`~blochsim.SignalModel.layout`.

        Returns
        -------
        float or torch.Tensor
            Repetition time, in seconds.
        """
        del protocol
        return played_s

    def played(self, **sequence: Any) -> dict[str, Any]:
        """Resolve the protocol parameters for :meth:`~blochsim.SignalModel.layout`.

        Merge parameters supplied at construction with the call-specific overrides,
        converting arrays to PyTorch tensors and excluding simulation settings.

        Parameters
        ----------
        **sequence
            Protocol arguments of this call.

        Returns
        -------
        dict
            ``{name: value}`` for every protocol argument :meth:`~blochsim.SignalModel.layout` receives.
        """
        given = {
            name: value for name, value in sequence.items() if name not in RUN_SETTINGS
        }
        return {**self.protocol, **read(given)}

    @property
    def rf_raster_time_s(self) -> float:
        """RF raster time of the pulse shapes, in seconds."""
        if self._described is not None:
            return self._described.rf_raster_time_s
        return _RF_RASTER_TIME_S

    def describe(self, **protocol: Any) -> SequenceDescription:
        """Return the :class:`~blochsim.sequence.SequenceDescription` of a protocol.

        Parameters
        ----------
        **protocol
            Arguments of :meth:`~blochsim.SignalModel.layout`, overriding those
            fixed at construction.

        Returns
        -------
        SequenceDescription
            The description generated from the layout, or the imported description
            when the model was constructed with an imported acquisition.
        """
        if self._imported_parts is not None:
            raise _CustomOperator(
                "a description cannot represent arbitrary torch operators"
            )
        if self._described is not None:
            return self._described
        protocol = {**self.protocol, **protocol}
        events, played_s = _arrange_operators(*self.layout(**protocol))
        return SequenceDescription(
            subsequence_index=0,
            tr_duration_us=1e6 * self.repetition_s(played_s, **protocol),
            events=events,
            rf_definitions=dict(self.rf_definitions),
            shim_definitions=dict(self.shims),
            crusher_dephasing_rad=self.crusher_dephasing_rad,
            voxel_size_m=self.voxel_size_m,
            slice_position_m=self.slice_position_m,
        )

    # -- what a signal model owes -------------------------------------------

    def evaluate(self, properties: Mapping[str, Any], **sequence: Any) -> torch.Tensor:
        """Return the signal of one simulation of the protocol.

        Parameters
        ----------
        properties : mapping
            Tissue property values by public name, as torch tensors in public
            units (ms, degrees, Hz).
        **sequence
            Run settings (``states``, ``repetitions``, ``record``,
            ``device``, ``execution``, ``across_slice``, ``lineshape``), each
            defaulting to the constructor's, and protocol arguments overriding
            the constructor's.

        Returns
        -------
        torch.Tensor
            Complex signal of the recorded ADC events, of shape
            ``(*voxel_shape, samples)``; with scalar properties there is no
            voxel axis.
        """
        given = dict(sequence)
        states = given.pop("states", self.states)
        settings = {
            "repetitions": given.pop("repetitions", self.repetitions),
            "record": given.pop("record", self.record),
            "device": given.pop("device", None),
            "rf_raster_time_s": self.rf_raster_time_s,
            "lineshape": absorption_mode(given.pop("lineshape", self.lineshape)),
        }
        target = given.pop("execution", self.execution)
        profile = across_the_slice(given.pop("across_slice", None)) or self.across_slice
        played = self.played(**given)
        tissue_error = None
        try:
            tissue = self._tissue(properties)
        except ValueError as error:
            # Custom operators may declare properties outside the native ABI.
            tissue_error = error
            tissue = self._tissue(properties, custom=True)
        try:
            described, events = self._structure(
                played,
                tissue,
                repetitions=settings["repetitions"],
                record=settings["record"],
                device=settings["device"],
                across_slice=profile,
            )
        except _CustomOperator:
            from ..sequence._custom import _SUPPORTED, run_custom

            declared = _fields(self.properties)
            unsupported = {
                name
                for name in (*properties, *self.tissue_defaults)
                if declared.get(name) is not None and declared[name] not in _SUPPORTED
            }
            if (
                unsupported
                or profile is not None
                or self.shims
                or self.voxel_size_m is not None
                or self.slice_position_m is not None
                or self.crusher_dephasing_rad != 0.0
            ):
                raise NotImplementedError(
                    "custom graphs currently support ideal single-pool EPG physics; unsupported: "
                    + ", ".join(sorted(unsupported))
                ) from None
            device = target_device(tissue, settings["device"])
            if target not in (None, "auto", device, str(device)):
                raise NotImplementedError(
                    "custom graphs execute on the requested tissue device without offload or sharding"
                ) from None
            if self._imported_parts is not None:
                parts = self._imported_parts
                total = self._described.tr_duration_us * 1e-6
            else:
                parts = self.layout(**played)
                from ..operators import SequenceOperator

                total = self.repetition_s(SequenceOperator(*parts).duration_s, **played)
            return run_custom(
                parts,
                duration_s=total,
                properties={**self.tissue_defaults, **properties},
                tissue=tissue,
                definitions=self.rf_definitions,
                states=states,
                repetitions=settings["repetitions"],
                record=settings["record"],
                device=device,
                receiver=self.receiver,
                raster_s=self.rf_raster_time_s,
            )
        # Native graphs must not silently ignore unimplemented tissue fields.
        if tissue_error is not None:
            raise tissue_error
        if target is not None:
            block = execution_device(target)
        elif _carries_a_gradient(properties, given):
            block = without_policy()
        else:
            block = nullcontext()
        with block:
            return (
                EpgEngine()
                .simulate(
                    described,
                    tissue,
                    nstates=states,
                    events=events,
                    across_slice=profile,
                    _receiver=self.receiver,
                    **settings,
                )
                .signal
            )

    def _shaped(self, signal: torch.Tensor, batch: tuple[int, ...]) -> torch.Tensor:
        # The engine gives a tissue of scalar properties no voxel axis, so a
        # leading axis of one is then a train or a readout, never a voxel.
        return super()._shaped(signal, batch) if batch else signal
