"""Execute contiguous native segments with explicit state at custom boundaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch

from ..magnetization import EPGMagnetization
from ._accelerators import simulate_native, voxel_slice_m
from ._description import (
    SequenceDescription,
    SequenceEvent,
    _resolve_operator_resources,
    ideal_rf_definition,
)
from ._operators import Operator, _CompositeOperator, _NativeOperator


def _schedule(
    parts: Sequence[Operator | tuple[Any, Operator]], start_s: Any = 0.0
) -> tuple[list[tuple[Any, SequenceEvent | Operator]], Any]:
    events = []
    cursor = start_s
    for part in parts:
        offset, operator = part if isinstance(part, tuple) else (None, part)
        when = cursor if offset is None else start_s + offset
        if (
            operator._composition is not None
            and type(operator).__call__ is Operator.__call__
        ):
            nested, _ = _schedule([operator._composition], when)
            events.extend(nested)
        elif (
            isinstance(operator, _CompositeOperator)
            and type(operator).__call__ is _CompositeOperator.__call__
        ):
            nested, _ = _schedule(operator.parts, when)
            events.extend(nested)
        elif (
            isinstance(operator, _NativeOperator)
            and type(operator).__call__ is _NativeOperator.__call__
        ):
            events.extend(
                (event.timestamp_us * 1e-6, event) for event in operator._emit(when)
            )
        else:
            events.append((when, operator))
        cursor = when + operator.duration_s
    return events, cursor


def _resolved_schedule(
    resources: SequenceDescription, events: list[tuple[Any, SequenceEvent | Operator]]
) -> tuple[SequenceDescription, list[tuple[Any, SequenceEvent | Operator]]]:
    resources = _resolve_operator_resources(
        replace(
            resources,
            events=tuple(
                event for _, event in events if isinstance(event, SequenceEvent)
            ),
        )
    )
    resolved = iter(resources.events)
    return resources, [
        (when, next(resolved) if isinstance(event, SequenceEvent) else event)
        for when, event in events
    ]


def _tensor_state(
    state: torch.Tensor,
    shape: torch.Size,
    locations: int,
    pools: tuple[str, ...],
    context: dict[str, Any],
) -> EPGMagnetization:
    """Expose the native boundary without averaging slice samples or pools."""
    axes = (
        *shape,
        *((locations,) if locations > 1 else ()),
        *((len(pools),) if len(pools) > 1 else ()),
        state.shape[-1],
    )
    return EPGMagnetization(
        *(state[:, component].reshape(axes) for component in range(3)),
        pool_names=pools,
        slice_positions=context["profile"].positions().to(state.device)
        if locations > 1
        else None,
        _context=context,
    )


def _packed_state(
    state: EPGMagnetization, atoms: int, pools: int, states: int
) -> torch.Tensor:
    return (
        torch.stack((state.Fplus, state.Fminus, state.Z), dim=0)
        .reshape(3, atoms, pools, states)
        .movedim(0, 1)
    )


def _play_native(
    description: SequenceDescription,
    initial: EPGMagnetization | None,
    context: dict[str, Any],
) -> tuple[EPGMagnetization, torch.Tensor]:
    from ._parameters import exchange_pool_count, features_of, wants_bound_pool
    from ._simulation import (
        _POOL_FRACTIONS,
        _absorption_table,
        _dynamic_transmit,
        _prepare_pools,
        _prepare_tissue,
        _resolve_transmit,
        _within_one_voxel,
    )

    tissue = context["tissue"]
    if "T2_PRIME" in features_of(tissue):
        raise NotImplementedError(
            "T2 prime is sample-only dephasing and cannot cross a custom state boundary"
        )
    resources = context["resources"]
    resources = replace(resources, events=(*resources.events, *description.events))
    device = context["device"]
    raster = resources.rf_raster_time_s
    profile = context["profile"]
    states = context["states"]
    tissue, transmit = _dynamic_transmit(tissue, resources, device)
    tissue, shims = _resolve_transmit(tissue, resources, device)
    _, shape, _ = _prepare_tissue(tissue, device, shims)
    # Additional custom-only tissue parameters can define the voxel batch.
    shape = torch.broadcast_shapes(shape, context["custom_shape"])
    if transmit is not None:
        channel_shape = torch.as_tensor(tissue.b1).shape
        transmit = (
            transmit.reshape(*channel_shape, transmit.shape[-1])
            .expand(*shape, transmit.shape[-1])
            .reshape(-1, transmit.shape[-1])
            .contiguous()
        )
    tissue = replace(
        tissue, t1_ms=torch.as_tensor(tissue.t1_ms, device=device).expand(shape)
    )
    prepared, shape, where = _prepare_tissue(tissue, device, shims)
    pools = exchange_pool_count(tissue)
    bound = wants_bound_pool(tissue.bound_fraction)
    _within_one_voxel(
        tissue.bound_fraction, *(getattr(tissue, p) for p in _POOL_FRACTIONS[:pools])
    )
    extra = _prepare_pools(tissue, shape, where) if pools > 1 else None
    names = ("water", *("bcde"[:pools]), *(("bound",) if bound else ()))
    absorption, origins = (
        _absorption_table(
            description,
            prepared[5],
            where,
            tissue.t2_bound_ms,
            spectral=context["lineshape"] == "spectral",
            rf_raster_time_s=raster,
        )
        if bound
        else (None, None)
    )
    locations = 1 if profile is None else int(profile.positions().numel())
    if initial is not None:
        if initial.pool_names != names:
            raise ValueError(
                f"state pools {initial.pool_names} do not match tissue pools {names}"
            )
        initial = _packed_state(
            initial, prepared[0].numel() * locations, len(names), states
        )
    accelerated = simulate_native(
        description,
        prepared,
        shape,
        repetitions=1,
        record=context["record"],
        nstates=states,
        slice_profile=profile,
        rf_raster_time_s=raster,
        lineshape=absorption,
        lineshape_origins_hz=origins,
        exchanging=pools > 0,
        transmit=transmit,
        pools=pools,
        extra_pools=extra,
        receiver=context["receiver"],
        boundary=True,
        initial=initial,
        resource_description=resources,
    )
    if accelerated is None:
        raise RuntimeError(f"no native state-boundary kernel for {where}")
    signal, *_, final = accelerated
    if prepared[0].numel():
        locations = final.shape[0] // prepared[0].numel()
    return _tensor_state(final, shape, locations, names, context), signal


def _play(
    events: Sequence[tuple[Any, SequenceEvent | Operator]],
    duration_s: Any,
    context: dict[str, Any],
    initial: EPGMagnetization | None = None,
) -> tuple[EPGMagnetization, torch.Tensor]:
    state = initial
    cursor = 0.0
    segment_start = 0.0
    segment = []
    samples = []

    def flush(when: Any) -> None:
        nonlocal state, segment, segment_start
        # The wait makes evolution through the entire native interval explicit.
        segment.append(SequenceEvent.wait((when - segment_start) * 1e6))
        description = replace(
            context["resources"],
            events=tuple(segment),
            tr_duration_us=(when - segment_start) * 1e6,
        )
        state, signal = _play_native(description, state, context)
        if signal.shape[-1]:
            samples.append(signal)
        segment = []
        segment_start = when

    for when, event in events:
        dt = torch.as_tensor(when - cursor)
        if dt.numel() != 1 or bool(dt < -1e-9):
            raise ValueError(
                "custom operators must be scheduled in chronological, nonoverlapping order"
            )
        cursor = when
        if isinstance(event, SequenceEvent):
            segment.append(replace(event, timestamp_us=(when - segment_start) * 1e6))
        else:
            flush(when)
            axes = 1 + (len(state.pool_names) > 1) + (state.slice_positions is not None)
            voxel_shape = state.Z.shape[:-axes]
            held = {}
            for name, value in context["properties"].items():
                tensor = torch.as_tensor(value, device=context["device"])
                try:
                    tensor = tensor.expand(voxel_shape)
                except RuntimeError:
                    # Per-channel transmit maps have a separate leading axis.
                    if context["field_map"].get(name) not in ("b1", "b1_phase_rad"):
                        raise
                held[name] = tensor
            # Parameter tensors retain their voxel shape; transmit maps may
            # additionally carry a channel axis.
            result = event(state, held)
            if not isinstance(result, EPGMagnetization) or any(
                t.shape != state.Z.shape
                or t.device != state.Z.device
                or t.dtype != state.Z.dtype
                for t in (result.Fplus, result.Fminus, result.Z)
            ):
                raise TypeError(
                    "Operator.apply must return EPGMagnetization with the original shape, dtype and device"
                )
            state = replace(
                result,
                pool_names=state.pool_names,
                slice_positions=state.slice_positions,
                _context=context,
            )
            cursor = when + event.duration_s
            segment_start = cursor
    if bool(torch.as_tensor(duration_s - cursor) < -1e-9):
        raise ValueError("custom operator extends beyond the repetition")
    flush(duration_s)
    if not samples:
        # Recover the voxel shape from the explicit state layout.
        axes = 1 + (len(state.pool_names) > 1) + (state.slice_positions is not None)
        return state, state.Z.new_empty((*state.Z.shape[:-axes], 0))
    return state, torch.cat(samples, dim=-1)


def run_custom(
    parts: Sequence,
    *,
    duration_s: Any,
    properties: Mapping,
    tissue: Any,
    description: SequenceDescription,
    states: int,
    repetitions: int,
    record: str,
    device: torch.device,
    receiver: complex,
    profile: Any = None,
    lineshape: str = "carrier",
    field_map: Mapping[str, str | None] | None = None,
) -> torch.Tensor:
    """Run alternating native segments and differentiable custom operations."""
    if not isinstance(states, int) or states < 1:
        raise ValueError("custom operators require an explicit positive states setting")
    if not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError("custom operators require a fixed positive repetition count")
    if record not in ("all", "acquired", "echo"):
        raise ValueError("record must be 'all', 'acquired' or 'echo'")
    from ._parameters import PUBLIC_PROPERTIES

    field_map = PUBLIC_PROPERTIES if field_map is None else field_map
    events, _ = _schedule(parts)
    resources = replace(
        description,
        events=tuple(event for _, event in events if isinstance(event, SequenceEvent)),
    )
    resources, events = _resolved_schedule(resources, events)
    resources = replace(resources, slice_position_m=voxel_slice_m(resources))
    from ._transition import _operator_slice_profile

    profile = _operator_slice_profile(resources, profile)
    context = dict(
        tissue=tissue,
        resources=resources,
        profile=profile,
        states=states,
        device=device,
        record=record,
        receiver=receiver,
        lineshape=lineshape,
        properties=properties,
        field_map=field_map,
        custom_shape=torch.broadcast_shapes(
            *(
                torch.as_tensor(value).shape
                for name, value in properties.items()
                if name in field_map and field_map[name] is None
            )
        ),
    )
    state = None
    for _ in range(repetitions):
        state, signal = _play(events, duration_s, context, state)
    return signal


def apply_to_state(
    operator: Operator, state: EPGMagnetization, tissue: Mapping
) -> EPGMagnetization:
    """Evaluate native operations on explicit state, without recording ADCs."""
    from ._parameters import PUBLIC_PROPERTIES
    from ._simulation import TissueProperties
    from ._transition import SliceProfile

    duration = operator.duration_s
    if isinstance(operator, _NativeOperator):
        events = [
            (event.timestamp_us * 1e-6, event) for event in operator._native_events(0.0)
        ]
    else:
        events, _ = _schedule(operator.parts)
    context = state._context
    if context is None:
        axes = 1 + (len(state.pool_names) > 1) + (state.slice_positions is not None)
        native = TissueProperties(
            **{
                PUBLIC_PROPERTIES[name]: value
                for name, value in tissue.items()
                if name in PUBLIC_PROPERTIES
            }
        )
        context = dict(
            tissue=native,
            resources=SequenceDescription(
                0,
                duration * 1e6,
                (),
                {0: ideal_rf_definition()},
            ),
            profile=SliceProfile(points=state.slice_positions)
            if state.slice_positions is not None
            else None,
            states=state.Z.shape[-1],
            device=state.Z.device,
            record="all",
            receiver=1.0,
            lineshape="carrier",
            properties=tissue,
            field_map=PUBLIC_PROPERTIES,
            custom_shape=state.Z.shape[:-axes],
        )
    else:
        # Keep the run's RF/geometry context but honour explicitly supplied
        # tissue changes when the custom operation calls a native operator.
        fields = context["field_map"]
        updates = {
            fields[name]: value
            for name, value in tissue.items()
            if fields.get(name) is not None
        }
        context = {
            **context,
            "tissue": replace(context["tissue"], **updates),
            "properties": tissue,
        }
    previous = context["resources"]
    resources, events = _resolved_schedule(previous, events)
    context = {
        **context,
        "resources": replace(resources, events=previous.events + resources.events),
    }
    final = _play(events, duration, context, state)[0]
    return replace(
        final,
        Fplus=final.Fplus.to(state.Fplus.dtype),
        Fminus=final.Fminus.to(state.Fminus.dtype),
        Z=final.Z.to(state.Z.dtype),
    )
