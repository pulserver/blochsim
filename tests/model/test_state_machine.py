"""The split between what an event does and what order events play in.

A trigger is a construction-time binding from a kind of event to the operator
that realizes it. What a protocol then produces is an ordinary description
whose events carry their own action word, so the fused kernels answer for it
exactly as they answer for a builder's -- which is what these tests hold it
to, at the bit where they can.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from blochsim import EPGModel, EventHandlers
from blochsim.models import MRFModel, SPGRTrainModel
from blochsim.operators import (
    CrushedRefocusing,
    Excitation,
    IdealInversion,
    Refocusing,
    SampleEchoCenter,
    SampleThenShift,
    SampleThenSpoil,
    SampleThenWait,
)
from blochsim.sequence._description import (
    EventAction,
    EventType,
    RfUse,
    ideal_rf_definition,
)
from blochsim.sequence._operators import _arrange_operators
from blochsim.sequence._simulation import EpgEngine

balanced_handlers = EventHandlers(
    excitation=Excitation,
    refocusing=Refocusing,
    readout=SampleThenWait,
    inversion=IdealInversion,
)
refocused_handlers = EventHandlers(
    excitation=Excitation,
    refocusing=CrushedRefocusing,
    readout=SampleEchoCenter,
    inversion=IdealInversion,
)
spoiled_handlers = EventHandlers(
    excitation=Excitation,
    refocusing=CrushedRefocusing,
    readout=SampleThenSpoil,
    inversion=IdealInversion,
)
unbalanced_handlers = EventHandlers(
    excitation=Excitation,
    refocusing=CrushedRefocusing,
    readout=SampleThenShift,
    inversion=IdealInversion,
)

FLIP = torch.linspace(5.0, 60.0, 12)
T1 = torch.tensor([600.0, 1000.0, 1400.0])
T2 = torch.tensor([40.0, 80.0, 120.0])
TISSUE = {"T1": T1, "T2": T2}


class Train(EPGModel):
    """One Excitation and one sample per repetition, however it is realized."""

    properties = {"T1": None, "T2": None}
    states = 8

    def layout(self, *, flip, TR):
        """Return one excitation and one sample per repetition."""
        angles = torch.deg2rad(torch.as_tensor(flip))
        parts = []
        for index in range(angles.numel()):
            parts.append(self.handlers.excitation(angles[index]))
            parts.append(self.handlers.readout(duration_s=TR * 1e-3))
        return parts


def _with(handlers):
    """Return the same protocol, realized by a different trigger table."""
    model = type("ConfiguredTrain", (Train,), {"handlers": handlers})
    return model(
        flip=FLIP,
        TR=10.0,
        crusher_dephasing_rad=torch.pi,
        voxel_size_m=1e-3,
    )


def test_a_trigger_is_a_choice() -> None:
    """Three readouts that differ must give three different answers.

    This is what the retired policy classes could not do: they named a
    sequence without deciding anything about it.
    """
    answers = [
        _with(table)(**TISSUE)
        for table in (balanced_handlers, unbalanced_handlers, spoiled_handlers)
    ]
    scale = max(float(answer.abs().max()) for answer in answers)
    assert scale > 0.0
    for first in range(len(answers)):
        for second in range(first + 1, len(answers)):
            assert float((answers[first] - answers[second]).abs().max()) > 1e-3 * scale


def test_swapping_a_trigger_back_restores_the_answer_to_the_bit() -> None:
    """The binding is the whole of the difference; nothing else is carried."""
    first = _with(unbalanced_handlers)(**TISSUE)
    _ = _with(spoiled_handlers)(**TISSUE)
    again = _with(unbalanced_handlers)(**TISSUE)
    assert torch.equal(first, again)


def test_the_trigger_leaves_the_description_ordinary() -> None:
    """After construction a trigger has no representation.

    What reaches the kernels is events carrying action words, which is what
    keeps the whole fused path -- packing, the feature mask, the subspace
    verdict, offload -- available to a protocol nobody shipped.
    """
    described = _with(unbalanced_handlers)._describe(flip=FLIP, TR=10.0)
    kinds = {event.type for event in described.events}
    assert kinds <= {EventType.RF, EventType.ADC, EventType.WAIT}
    wound = [
        event for event in described.events if event.action & EventAction.CRUSH_AFTER
    ]
    assert len(wound) == FLIP.numel()


def test_a_shipped_simulator_reaches_the_fused_kernels(monkeypatch) -> None:
    """A fast path has to be shown taken, not inferred from agreement."""
    from blochsim.sequence import _accelerators

    seen: list[int] = []
    original = _accelerators._run_packed

    def watched(*args, **kwargs):
        seen.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(_accelerators, "_run_packed", watched)
    MRFModel(flip=FLIP, TR=10.0)(**TISSUE)
    assert seen, "the protocol did not reach the packed launcher"


def test_a_protocol_with_no_layout_says_so() -> None:
    """The message names both ways of saying what a sequence plays."""

    class Empty(EPGModel):
        properties = {"T1": None, "T2": None}

    with pytest.raises(TypeError, match="layout"):
        Empty()(**TISSUE)


def test_a_description_handed_over_whole_skips_the_layout() -> None:
    """The path a stream from a scanner takes.

    No layout is walked and no sequence parameter is named again: what arrives
    is played back through the same handlers that would have laid it down, so
    the answer is the one the protocol itself gives.
    """
    protocol = _with(unbalanced_handlers)
    described = protocol._describe(flip=FLIP, TR=10.0)

    handed = type(protocol)(_description=described, states=8)
    assert torch.equal(handed(**TISSUE), protocol(**TISSUE))

    # Re-emitted through the model's own handlers, and the same stream comes
    # back: every event of the same kind, at the same instant, dephasing alike.
    again = handed._describe()
    assert len(again.events) == len(described.events)
    for was, now in zip(described.events, again.events, strict=True):
        assert was.type is now.type
        assert was.action is now.action
        assert float(was.timestamp_us) == pytest.approx(float(now.timestamp_us))


def test_which_simulator_reads_a_stream_is_what_decides_the_dephasing() -> None:
    """Because the transport carries none of it.

    A description says a pulse was played and a window was opened; the
    gradients between them are not on the wire. They belong to the sequence
    family, and the family is the simulator the stream is handed to -- so the
    same events read as a refocused train and as an unbalanced one have to
    give different answers, or the choice was doing nothing.
    """
    refocused = _with(refocused_handlers)
    described = refocused._describe(flip=FLIP, TR=10.0)

    as_refocused = type(refocused)(_description=described, states=8)
    as_unbalanced = type(_with(unbalanced_handlers))(_description=described, states=8)

    one = as_refocused(**TISSUE)
    other = as_unbalanced(**TISSUE)
    assert float((one - other).abs().max() / one.abs().max()) > 0.1


def test_a_handed_over_description_agrees_with_the_engine_directly() -> None:
    """Nothing is added between a stream and the kernels."""
    protocol = _with(spoiled_handlers)
    described = protocol._describe(flip=FLIP, TR=10.0)
    handed = type(protocol)(_description=described, states=8)

    from blochsim.sequence._simulation import TissueProperties

    direct = (
        EpgEngine()
        .simulate(described, TissueProperties(t1_ms=T1, t2_ms=T2), nstates=8)
        .signal
    )
    assert torch.equal(handed(**TISSUE), direct)


def test_the_protocol_may_be_overridden_per_call() -> None:
    """A sequence optimizer changes the schedule without rebuilding the object."""
    protocol = MRFModel(flip=FLIP, TR=10.0)
    first = protocol(**TISSUE)
    other = protocol(flip=0.5 * FLIP, **TISSUE)
    assert not torch.equal(first, other)
    assert torch.equal(protocol(**TISSUE), first)


def test_a_trigger_table_defaults_to_the_bare_operators() -> None:
    """An unassigned slot is the plain event, not a surprise."""
    from blochsim.operators import Excitation, Refocusing, Sample

    table = EventHandlers()
    assert table.excitation is Excitation
    assert table.readout is Sample
    assert table.refocusing is Refocusing
    assert table.unknown is None


def test_distinct_readout_handlers() -> None:
    """Handlers for different readout operations are distinct."""
    tables = {
        "balanced": balanced_handlers,
        "unbalanced": unbalanced_handlers,
        "spoiled": spoiled_handlers,
        "refocused": refocused_handlers,
    }
    for name, table in tables.items():
        assert table != EventHandlers(), f"{name} decides nothing"
    assert len({table.readout for table in tables.values()}) == len(tables)


def test_the_definitions_come_from_the_model() -> None:
    """A pulse is physics, so the RF resources travel with the model."""
    described = _with(unbalanced_handlers)._describe(flip=FLIP, TR=10.0)
    assert set(described.rf_definitions) == {0}
    assert described.rf_definitions[0] == ideal_rf_definition()


def test_a_gradient_standing_on_its_own_does_not_survive_the_round_trip() -> None:
    """The limit of reading a stream through handlers.

    A handler reinstates what a pulse or a sample implies -- crushers around a
    refocusing pulse, a winding after an unbalanced sample -- which is exactly
    what the transport drops. A preparation's own spoiler is neither a pulse
    nor a sample, so nothing reinstates it, and a stream arriving from a
    scanner could not have carried it either.
    """
    from blochsim._model._state_machine import realised
    from blochsim.operators import Excitation, SpoilTransverse, Wait
    from blochsim.sequence._description import EventAction

    class Prepared(EPGModel):
        properties = Train.properties
        handlers = spoiled_handlers
        states = 1

        def layout(self, *, TS, flip):
            parts = []
            for wait_s in torch.atleast_1d(torch.as_tensor(TS)) * 1e-3:
                parts += [
                    Excitation(0.5 * torch.pi) @ SpoilTransverse(),
                    Wait(wait_s),
                    self.handlers.excitation(torch.deg2rad(torch.as_tensor(flip))),
                    self.handlers.readout(0.0),
                ]
            return parts

    protocol = Prepared(TS=torch.tensor([100.0, 400.0]), flip=10.0, **TISSUE)
    described = protocol._describe(TS=torch.tensor([100.0, 400.0]), flip=10.0)

    def spoilers(stream):
        return [e for e in stream.events if e.action is EventAction.SPOIL_AFTER]

    # Two per block: the preparation's own, and the one the spoiled readout
    # brings with it. Only the readout's is reinstated.
    assert len(spoilers(described)) == 4
    assert len(spoilers(realised(described, protocol.handlers))) == 2


def test_shim_definition_reaches_the_pulses():
    """Two channels driven in anti-phase put nothing on a voxel that sums them.

    The shim is a run setting rather than a property, so the check is that it
    reaches the description a layout builds and, from there, the kernels: an
    array whose sensitivities are alike cancels exactly when the drive is a
    half turn apart, and does not when it is not.
    """
    from blochsim.models import FSEModel
    from blochsim.sequence._description import ShimDefinition

    array = dict(
        T1=torch.tensor([1000.0]),
        T2=torch.tensor([100.0]),
        B1=torch.ones(2, 1),
        B1phase=torch.zeros(2, 1),
    )

    def played(phase_rad):
        train = FSEModel(
            ESP=5.0,
            flip=torch.full((4,), 150.0),
            states=12,
            _shims={0: ShimDefinition(0, (0.5, 0.5), (0.0, phase_rad))},
        )
        return train(**array).abs()

    assert torch.allclose(played(math.pi), torch.zeros(1, 4), atol=1e-6)
    assert played(0.0).max() > 0.5


@pytest.mark.parametrize(
    ("use", "slot"),
    [
        (RfUse.PREPARATION, "preparation"),
        (RfUse.OTHER, "other"),
        (RfUse.UNKNOWN, "unknown"),
    ],
)
def test_a_pulse_is_played_by_the_handler_its_rf_use_names(use, slot) -> None:
    """Each Pulseq RF use can have a handler of its own.

    The same stream is read twice: through the defaults, where the pulses play
    as excitations, and through a class whose handler for that use plays no
    rotation, which leaves nothing to sample.
    """
    described = Train(flip=FLIP, TR=10.0)._describe(flip=FLIP, TR=10.0)
    tagged = replace(
        described,
        events=tuple(
            replace(event, params=(event.params[0], int(use), *event.params[2:]))
            if event.type == EventType.RF
            else event
            for event in described.events
        ),
    )

    class Unrotated(Excitation):
        def __init__(self, flip_rad, phase_rad=0.0, **metadata):
            super().__init__(0.0 * flip_rad, phase_rad, **metadata)

    silenced_class = type(
        "Silenced",
        (Train,),
        {"handlers": replace(Train.handlers, **{slot: Unrotated})},
    )

    played = Train(_description=tagged, states=8)(**TISSUE)
    expected = Train(_description=described, states=8)(**TISSUE)
    silenced = silenced_class(_description=tagged, states=8)(**TISSUE)

    torch.testing.assert_close(played, expected)
    assert float(silenced.abs().max()) < 1e-6


def test_default_refocusing_does_not_add_crushers():
    events, _ = _arrange_operators(EventHandlers().refocusing(math.pi))
    assert len(events) == 1
    assert events[0].action is EventAction.NONE


@pytest.mark.parametrize("use", [RfUse.PREPARATION, RfUse.OTHER, RfUse.UNKNOWN])
def test_unassigned_rf_role_and_metadata_are_preserved(use):
    from blochsim._model._state_machine import realised

    description = Train(flip=FLIP, TR=10.0)._describe()
    tagged = replace(
        description,
        events=tuple(
            replace(event, params=(event.params[0], int(use), *event.params[2:]))
            if event.type is EventType.RF
            else event
            for event in description.events
        ),
    )
    rf = [event for event in tagged.events if event.type is EventType.RF]
    result = realised(tagged, EventHandlers())
    actual = [event for event in result.events if event.type is EventType.RF]
    assert len(actual) == len(rf)
    for received, original in zip(actual, rf, strict=True):
        assert received.params == original.params
        assert received.timestamp_us == pytest.approx(original.timestamp_us)


def test_import_rejects_handler_that_cannot_receive_rf_metadata():
    class Incomplete(Excitation):
        def __init__(self, flip_rad):
            super().__init__(flip_rad)

    description = Train(flip=FLIP, TR=10.0)._describe()
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        type(
            "IncompleteTrain",
            (Train,),
            {"handlers": replace(Train.handlers, excitation=Incomplete)},
        )(_description=description)


def test_protocol_dependent_import_requires_explicit_handlers():
    description = Train(flip=FLIP, TR=10.0)._describe()
    with pytest.raises(ValueError, match="declare handlers"):
        SPGRTrainModel(_description=description)
    type("ImportedSPGR", (SPGRTrainModel,), {"handlers": EventHandlers()})(
        _description=description
    )


def test_spgr_train_honors_custom_excitation():
    class Unrotated(Excitation):
        def __init__(self, flip_rad, phase_rad=0.0):
            super().__init__(0.0 * flip_rad, phase_rad)

    protocol = dict(flip=FLIP, TR=10.0, TE=3.0, nshots=len(FLIP), pulse_duration=0.0)

    class CustomSPGR(SPGRTrainModel):
        handlers = replace(SPGRTrainModel.handlers, excitation=Unrotated)

    model = CustomSPGR(**protocol)
    assert model(**TISSUE).abs().max() < 1e-6


def test_geometry_override_applies_to_the_call_without_mutating_the_model():
    protocol = _with(unbalanced_handlers)
    tissue = {**TISSUE, "D": 2.0}
    geometry = {"crusher_dephasing_rad": 2 * torch.pi, "voxel_size_m": 2e-6}
    baseline = protocol(**tissue)
    adjusted = protocol(**tissue, **geometry)
    configured = type(protocol)(flip=FLIP, TR=10.0, **geometry)
    torch.testing.assert_close(adjusted, configured(**tissue))
    assert not torch.allclose(adjusted, baseline)
    torch.testing.assert_close(protocol(**tissue), baseline)

    described = protocol._describe(flip=FLIP, TR=10.0)
    imported = type(protocol)(_description=described, states=8)
    reference = type(protocol)(_description=replace(described, **geometry), states=8)
    torch.testing.assert_close(imported(**tissue, **geometry), reference(**tissue))
    torch.testing.assert_close(imported(**tissue), baseline)


def test_repetition_override_belongs_to_model_or_raw_adc_result():
    from blochsim import SimulationResult

    model = _with(unbalanced_handlers)
    with pytest.raises(TypeError, match="repetitions belong"):
        model(**TISSUE, repetitions=2)
    raw = SimulationResult(model, repetitions=3, **TISSUE)
    repeated = model._bind(_repetitions=3)
    expected = SimulationResult(repeated, **TISSUE)
    torch.testing.assert_close(raw.signal, expected.signal)
    assert torch.equal(raw.repetition, expected.repetition)
    assert raw.repetition.max() > SimulationResult(model, **TISSUE).repetition.max()
