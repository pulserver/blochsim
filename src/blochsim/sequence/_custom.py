"""Differentiable execution of graphs containing user-defined operations.

The native lowering path remains the implementation for all-native graphs.
This path supports ideal, single-pool EPG transitions and user torch code.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch

from ..magnetization import EPGMagnetization
from ._accelerators import _record_event
from ._description import (
    EventAction,
    EventType,
    RfMode,
    RfUse,
    SequenceEvent,
    ideal_rf_definition,
)
from ._operators import Operator, SequenceOperator, _NativeOperator


def _schedule(
    parts: Sequence[Operator | tuple[Any, Operator]], start_s: Any = 0.0
) -> tuple[list[tuple[Any, SequenceEvent | Operator]], Any]:
    events = []
    cursor = start_s
    for part in parts:
        offset, operator = part if isinstance(part, tuple) else (None, part)
        when = cursor if offset is None else start_s + offset
        if (
            isinstance(operator, SequenceOperator)
            and type(operator).apply is SequenceOperator.apply
        ):
            nested, _ = _schedule(operator.parts, when)
            events.extend(nested)
        elif (
            isinstance(operator, _NativeOperator)
            and type(operator).apply is _NativeOperator.apply
        ):
            events.extend(
                (event.timestamp_us * 1e-6, event) for event in operator._emit(when)
            )
        else:
            events.append((when, operator))
        cursor = when + operator.duration_s
    return events, cursor


def _relax(
    state: EPGMagnetization, tissue: Mapping[str, torch.Tensor], dt: torch.Tensor
) -> EPGMagnetization:
    e1 = torch.exp(-1000 * dt / tissue["t1_ms"].clamp_min(1e-6))[..., None]
    e2 = torch.exp(
        -1000 * dt / tissue["t2_ms"].clamp_min(1e-6)
        - 2j * torch.pi * tissue["b0_hz"] * dt
    )[..., None]
    recovery = tissue["m0"][..., None] * (1 - e1)
    z = state.Z * e1
    z = torch.cat((z[..., :1] + recovery, z[..., 1:]), dim=-1)
    return EPGMagnetization(state.Fplus * e2, state.Fminus * e2.conj(), z)


def _shift(state: EPGMagnetization) -> EPGMagnetization:
    zero = torch.zeros_like(state.Fminus[..., :1])
    minus = torch.cat((state.Fminus[..., 1:], zero), dim=-1)
    plus = torch.cat((minus[..., :1].conj(), state.Fplus[..., :-1]), dim=-1)
    return replace(state, Fplus=plus, Fminus=minus)


def _rotate(
    state: EPGMagnetization,
    tissue: Mapping[str, torch.Tensor],
    event: SequenceEvent,
    definitions: Mapping,
    raster_s: float,
) -> EPGMagnetization:
    if event.rf_use is RfUse.INVERSION:
        return replace(state, Z=-tissue["inversion_efficiency"][..., None] * state.Z)
    if event.rf_use is RfUse.SATURATION:
        raise NotImplementedError("custom graphs do not support semisolid saturation")
    if (
        event.rf_shim_id
        or event.rf_frequency_hz != 0
        or event.slice_select_gradient_hz_per_m != 0
    ):
        raise NotImplementedError(
            "custom graphs currently support nonselective ideal RF pulses only"
        )
    definition = definitions[event.rf_definition_id]
    if definition.rf_mode() is not RfMode.INSTANT:
        raise NotImplementedError(
            "custom graphs currently support nonselective instantaneous RF definitions only"
        )
    flip, integral_phase = definition.flip_angle(
        event.rf_amplitude_hz, rf_raster_time_s=raster_s
    )
    alpha = tissue["b1"][..., None] * torch.as_tensor(flip, device=state.Z.device)
    phi = tissue["b1_phase_rad"][..., None] + torch.as_tensor(
        event.rf_phase_rad + integral_phase, device=state.Z.device
    )
    p = torch.exp(1j * phi)
    c, s = alpha.cos(), alpha.sin()
    a, b = 0.5 * (1 + c), 0.5 * (1 - c)
    fp, fm, z = state.Fplus, state.Fminus, state.Z
    return EPGMagnetization(
        a * fp + b * p.square() * fm - 1j * s * p * z,
        b * p.conj().square() * fp + a * fm + 1j * s * p.conj() * z,
        -0.5j * s * p.conj() * fp + 0.5j * s * p * fm + c * z,
    )


def _event(
    state: EPGMagnetization,
    event: SequenceEvent,
    tissue: Mapping[str, torch.Tensor],
    definitions: Mapping,
    record: str,
    raster_s: float,
) -> tuple[EPGMagnetization, torch.Tensor | None]:
    if event.action & EventAction.CRUSH_BEFORE:
        state = _shift(state)
    sample = None
    if event.type is EventType.RF:
        state = _rotate(state, tissue, event, definitions, raster_s)
    elif event.type is EventType.ADC and _record_event(event, record):
        phase = torch.as_tensor(event.adc_phase_rad, device=state.Z.device)
        sample = state.Fplus[..., 0] * torch.exp(-1j * phase)
    if event.action & (EventAction.SHIFT_AFTER | EventAction.CRUSH_AFTER):
        state = _shift(state)
    if event.action & EventAction.SPOIL_AFTER:
        state = replace(
            state,
            Fplus=torch.zeros_like(state.Fplus),
            Fminus=torch.zeros_like(state.Fminus),
        )
    return state, sample


_SUPPORTED = (
    "t1_ms",
    "t2_ms",
    "m0",
    "b1",
    "b1_phase_rad",
    "b0_hz",
    "inversion_efficiency",
)


def run_custom(
    parts: Sequence,
    *,
    duration_s: Any,
    properties: Mapping,
    tissue: Any,
    definitions: Mapping,
    states: int,
    repetitions: int,
    record: str,
    device: torch.device,
    receiver: complex,
    raster_s: float = 1e-6,
) -> torch.Tensor:
    """Simulate a graph with explicit torch magnetization transitions."""
    if not isinstance(states, int) or states < 1:
        raise ValueError("custom operators require an explicit positive states setting")
    if not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError("custom operators require a fixed positive repetition count")
    if record not in ("all", "acquired", "echo"):
        raise ValueError("record must be 'all', 'acquired' or 'echo'")
    values = {
        name: torch.as_tensor(getattr(tissue, name), device=device)
        for name in _SUPPORTED
    }
    held = {
        name: torch.as_tensor(value, device=device)
        for name, value in properties.items()
    }
    shape = torch.broadcast_shapes(
        *(value.shape for value in (*values.values(), *held.values()))
    )
    values = {name: value.expand(shape) for name, value in values.items()}
    state = EPGMagnetization.equilibrium(values["m0"], states=states)
    held = {name: value.expand(shape) for name, value in held.items()}
    events, _ = _schedule(parts)
    for rep in range(repetitions):
        state, samples = _play(
            events,
            state,
            values,
            held,
            definitions,
            duration_s,
            record,
            raster_s,
            finish=rep != repetitions - 1,
        )
    if not samples:
        return state.Z.new_empty((*shape, 0))
    return torch.stack(samples, dim=-1) * receiver


def _play(
    events: Sequence[tuple[Any, SequenceEvent | Operator]],
    state: EPGMagnetization,
    values: Mapping[str, torch.Tensor],
    held: Mapping[str, torch.Tensor],
    definitions: Mapping,
    duration_s: Any,
    record: str,
    raster_s: float,
    *,
    finish: bool,
) -> tuple[EPGMagnetization, list[torch.Tensor]]:
    """Play one ordered graph on the given magnetization state."""
    device = state.Z.device

    def time(value: Any) -> torch.Tensor:
        return torch.as_tensor(value, device=device, dtype=state.Z.real.dtype)

    samples = []
    cursor = time(0.0)
    for when, operator in events:
        when = time(when)
        dt = when - cursor
        if dt.numel() != 1 or bool(dt < -1e-9):
            raise ValueError(
                "custom operators must be scheduled in chronological, nonoverlapping order"
            )
        state = _relax(state, values, dt.clamp_min(0))
        cursor = when
        if isinstance(operator, SequenceEvent):
            state, sample = _event(
                state, operator, values, definitions, record, raster_s
            )
            if sample is not None:
                samples.append(sample)
        else:
            result = operator.apply(state, held)
            if not isinstance(result, EPGMagnetization) or any(
                t.shape != state.Z.shape
                or t.device != device
                or t.dtype != state.Z.dtype
                for t in (result.Fplus, result.Fminus, result.Z)
            ):
                raise TypeError(
                    "Operator.apply must return EPGMagnetization with the original shape, dtype and device"
                )
            state = result
            cursor = when + time(operator.duration_s)
    dt = time(duration_s) - cursor
    if dt.numel() != 1 or bool(dt < -1e-9):
        raise ValueError("custom operator extends beyond the repetition")
    if finish:
        state = _relax(state, values, dt.clamp_min(0))
    return state, samples


def apply_to_state(
    operator: Operator, state: EPGMagnetization, tissue: Mapping[str, torch.Tensor]
) -> EPGMagnetization:
    """Evaluate native state transitions eagerly on a public torch state."""
    from ._parameters import PUBLIC_PROPERTIES
    from ._simulation import TissueProperties

    values = {}
    held = {
        name: torch.as_tensor(value, device=state.Z.device).expand(state.Z.shape[:-1])
        for name, value in tissue.items()
    }
    for name, value in held.items():
        field = PUBLIC_PROPERTIES.get(name)
        if field is not None:
            if field not in _SUPPORTED:
                raise NotImplementedError(
                    f"eager state transitions do not support {name}"
                )
            values[field] = value
    native = TissueProperties(**values)
    values = {
        name: torch.as_tensor(getattr(native, name), device=state.Z.device).expand(
            state.Z.shape[:-1]
        )
        for name in _SUPPORTED
    }
    duration = operator.duration_s
    if isinstance(operator, _NativeOperator):
        events = [
            (event.timestamp_us * 1e-6, event) for event in operator._native_events(0.0)
        ]
    else:
        events, _ = _schedule(operator.parts)
    return _play(
        events,
        state,
        values,
        held,
        {0: ideal_rf_definition()},
        duration,
        "all",
        1e-6,
        finish=True,
    )[0]
