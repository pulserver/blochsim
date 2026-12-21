"""Torch custom transitions compose with native physical operators."""

from dataclasses import replace

import pytest
import torch

from blochsim import EPGModel, EventHandlers
from blochsim.magnetization import EPGMagnetization
from blochsim.operators import Excitation, Operator, Refocusing, Sample, Wait
from blochsim.sequence._description import (
    SequenceDescription,
    ShimDefinition,
    ideal_rf_definition,
)
from blochsim.sequence._operators import _CompositeOperator as SequenceOperator
from blochsim.sequence._transition import SliceProfile as ExactSliceProfile


class Attenuate(Operator):
    def __call__(self, magnetization, tissue):
        factor = tissue["attenuation"][..., None]
        return replace(
            magnetization,
            Fplus=magnetization.Fplus * factor,
            Fminus=magnetization.Fminus * factor,
        )


class Readout(SequenceOperator):
    def __init__(self, phase_rad=0.0, *, role=0, is_echo=True):
        super().__init__(Attenuate(), Sample(phase_rad, role=role, is_echo=is_echo))


class CustomGRE(EPGModel):
    properties = {"T1": None, "T2": None, "M0": None, "B1": None, "attenuation": None}
    handlers = EventHandlers(readout=Readout)
    states = 1

    def layout(self, *, TE):
        return [
            self.handlers.excitation(torch.pi / 2),
            Wait(TE * 1e-3),
            self.handlers.readout(),
        ]


def test_custom_torch_operator_signal_and_derivatives():
    t2 = torch.tensor([40.0, 100.0])
    attenuation = torch.tensor([0.5, 0.8], requires_grad=True)
    model = CustomGRE(TE=20.0)
    tissue = dict(T1=1000.0, T2=t2, attenuation=attenuation)
    decay = torch.exp(-20 / t2)
    want = -1j * attenuation * decay
    signal, jac = model._jacobian(diff="attenuation", **tissue)
    torch.testing.assert_close(signal[..., 0], want)
    torch.testing.assert_close(jac[..., 0], -1j * decay)
    model(**tissue).abs().sum().backward()
    torch.testing.assert_close(attenuation.grad, decay)


def test_imported_description_uses_custom_readout():
    description = SequenceDescription.from_operators(
        Excitation(torch.pi / 2), Wait(0.02), Sample()
    )
    model = CustomGRE(_description=description, states=1)
    actual = model(T1=1000.0, T2=100.0, attenuation=0.25)
    torch.testing.assert_close(
        actual, torch.tensor([-0.25j * torch.exp(torch.tensor(-0.2))])
    )
    with pytest.raises(NotImplementedError, match="description cannot represent"):
        model._describe()


def test_equilibrium_and_unsupported_physics():
    m0 = torch.tensor([1.0, 2.0])
    state = EPGMagnetization(m0=m0, states=3)
    assert state.Z.shape == (2, 3)
    torch.testing.assert_close(state.Z[:, 0].real, m0)
    assert state.Fplus.abs().max() == 0
    with pytest.raises(NotImplementedError, match="T2 prime"):
        CustomGRE(TE=20)(T1=1000.0, T2=100.0, attenuation=0.5, T2prime=50.0)
    with pytest.raises(ValueError, match="fixed positive repetition"):
        CustomGRE(TE=20)(T1=1000.0, T2=100.0, attenuation=0.5, _repetitions="auto")


def test_eager_native_composition_updates_the_public_state():
    tissue = {"T1": torch.tensor(1000.0), "T2": torch.tensor(80.0)}
    state = EPGMagnetization(states=2)
    played = (Excitation(torch.pi / 2) @ Wait(0.04))(state, tissue)
    torch.testing.assert_close(played.Fplus[0], -1j * torch.exp(torch.tensor(-0.5)))
    torch.testing.assert_close(played.Z[0].real, 1 - torch.exp(torch.tensor(-0.04)))


def test_native_and_mixed_graph_agree_in_an_ideal_echo_train():
    from blochsim.operators import CrushedRefocusing

    class Identity(Operator):
        def __call__(self, magnetization, tissue):
            return magnetization

    class Echo(EPGModel):
        states = 8

        def layout(self, *, flip):
            return [
                Excitation(torch.pi / 2),
                Wait(0.02),
                CrushedRefocusing(flip),
                Wait(0.02),
                Sample(),
            ]

    class Mixed(Echo):
        def layout(self, *, flip):
            return [*super().layout(flip=flip), Identity()]

    tissue = dict(
        T1=torch.tensor([800.0, 1200.0]),
        T2=torch.tensor([70.0, 120.0]),
        B1=torch.tensor([0.85, 1.0]),
    )
    native = Echo(flip=2.7)(**tissue)
    mixed = Mixed(flip=2.7)(**tissue)
    torch.testing.assert_close(native, mixed, atol=2e-6, rtol=2e-5)


def test_override_native_operator_can_call_parent_apply():
    class AttenuatedExcitation(Excitation):
        def __call__(self, magnetization, tissue):
            state = super().__call__(magnetization, tissue)
            return replace(state, Fplus=0.5 * state.Fplus, Fminus=0.5 * state.Fminus)

    class GRE(EPGModel):
        states = 1
        handlers = EventHandlers(excitation=AttenuatedExcitation)

        def layout(self):
            return [self.handlers.excitation(torch.pi / 2), self.handlers.readout()]

    torch.testing.assert_close(GRE()(T1=1000.0, T2=80.0), torch.tensor([-0.5j]))


def test_mixed_graph_precession_matches_closed_form():
    model = CustomGRE(TE=20.0)
    signal = model(T1=1000.0, T2=100.0, B0=12.0, M0=2.0, attenuation=0.5)
    want = -1j * torch.exp(torch.tensor(-0.2 - 2j * torch.pi * 12 * 0.02))
    torch.testing.assert_close(signal[0], want)


@pytest.mark.parametrize("pools", [0, 1, 2])
@pytest.mark.parametrize("slice_points", [None, 3])
def test_native_boundary_preserves_physics(pools, slice_points):
    from blochsim.operators import CrushedRefocusing

    class Identity(Operator):
        def __call__(self, magnetization, tissue):
            assert len(magnetization.pool_names) == pools + 2
            if slice_points:
                assert magnetization.slice_positions.numel() == slice_points
            return magnetization

    class Echo(EPGModel):
        states = 8

        def layout(self):
            return [
                Excitation(torch.pi / 2),
                Wait(0.01),
                CrushedRefocusing(2.4),
                Wait(0.01),
                Sample(),
                Wait(0.02),
                Sample(),
            ]

    class Mixed(Echo):
        def layout(self):
            events = super().layout()
            return [*events[:3], Identity(), *events[3:5], Identity(), *events[5:]]

    fields = dict(
        T1=torch.tensor([900.0, 1300.0]),
        T2=80.0,
        M0=torch.tensor([0.3, 1.8]),
        B0=21.0,
        B1=0.87,
        B1phase=0.3,
        D=0.8,
        v=0.001,
        bound_fraction=0.08,
        bound_exchange=30.0,
    )
    if pools:
        fields.update(poolB_fraction=0.08, poolB_exchange=30.0, poolB_shift=-20.0)
    if pools == 2:
        fields.update(poolC_fraction=0.07, poolC_exchange=50.0, poolC_shift=30.0)
    settings = dict(crusher_dephasing_rad=3.14, voxel_size_m=0.002, _repetitions=2)
    if slice_points:
        settings["_across_slice"] = ExactSliceProfile(points=slice_points)
    native = Echo(**settings)
    mixed = Mixed(**settings)
    want = native(**fields)
    actual = mixed(**fields)
    torch.testing.assert_close(actual, want, atol=3e-6, rtol=3e-5)
    _, reference = native._jacobian(diff="T2", **fields)
    _, derivative = mixed._jacobian(diff="T2", **fields)
    torch.testing.assert_close(derivative, reference, atol=3e-7, rtol=4e-4)


@pytest.mark.parametrize("kind", ["shaped", "static", "dynamic"])
def test_mixed_graph_rf_resources(kind):
    from sequence.test_dynamic_transmit import _per_channel, _pulse

    class Identity(Operator):
        def __call__(self, magnetization, tissue):
            return magnetization

    class Native(EPGModel):
        states = 2

        def layout(self):
            return [
                Excitation(1.0, _definition_id=1),
                Wait(0.01),
                Refocusing(1.3, _definition_id=1, _shim_id=int(kind == "static")),
                Sample(),
            ]

    class Mixed(Native):
        def layout(self):
            a, b, c, d = super().layout()
            return [a, b, Identity(), c, Identity(), d]

    settings = dict(_across_slice=ExactSliceProfile(points=3))
    fields = dict(T1=torch.tensor([1000.0, 1200.0]), T2=80.0, B0=14.0)
    if kind == "shaped":
        definition = replace(_pulse(samples=32), id=1)
    elif kind == "static":
        definition = replace(_pulse(samples=32), id=1)
        settings["_shims"] = {
            0: ShimDefinition(0, (0.5, 0.5), (0.0, 0.0)),
            1: ShimDefinition(1, (0.7, 0.3), (0.0, 0.6)),
        }
        fields.update(
            B1=torch.tensor([[0.7, 1.1], [1.2, 0.8]]),
            B1phase=torch.tensor([[0.0, 0.2], [0.3, 0.4]]),
        )
    else:
        definition = _per_channel(samples=32)
        fields.update(
            B1=torch.tensor([[0.7, 1.1], [1.2, 0.8]]),
            B1phase=torch.tensor([[0.0, 0.2], [0.3, 0.4]]),
        )
    settings["_rf_definitions"] = {0: ideal_rf_definition(), 1: definition}
    want = Native(**settings)(**fields)
    actual = Mixed(**settings)(**fields)
    torch.testing.assert_close(actual, want, atol=3e-6, rtol=3e-5)


def test_native_boundary_arbitrary_state_derivatives():
    t2 = torch.tensor(80.0, requires_grad=True)
    amplitude = torch.tensor(0.42, requires_grad=True)
    state = EPGMagnetization(states=3)
    transverse = amplitude * torch.tensor([1 + 2j, 2 - 1j, 0.3 + 0.2j])
    state = replace(state, Fplus=transverse, Fminus=transverse.conj())
    result = Wait(0.02)(state, {"T1": 1000.0, "T2": t2, "B0": 12.0})
    expected = transverse * torch.exp(-20 / t2 - 2j * torch.pi * 12 * 0.02)
    torch.testing.assert_close(result.Fplus, expected)
    observed = result.Fplus.abs().square().sum()
    reference = expected.abs().square().sum()
    actual_grads = torch.autograd.grad(observed, (amplitude, t2), create_graph=True)
    reference_grads = torch.autograd.grad(reference, (amplitude, t2), create_graph=True)
    for actual, want in zip(actual_grads, reference_grads, strict=True):
        torch.testing.assert_close(actual, want)
    actual_second = torch.autograd.grad(actual_grads[0], t2)
    reference_second = torch.autograd.grad(reference_grads[0], t2)
    torch.testing.assert_close(actual_second, reference_second)
