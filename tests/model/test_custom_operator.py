"""Torch custom transitions compose with native physical operators."""

from dataclasses import replace

import pytest
import torch

from blochsim import EventHandlers, SignalModel
from blochsim.magnetization import EPGMagnetization
from blochsim.operators import Excitation, Operator, Sample, SequenceOperator, Wait
from blochsim.sequence import SequenceDescription


class Attenuate(Operator):
    def apply(self, magnetization, tissue):
        factor = tissue["attenuation"][..., None]
        return replace(
            magnetization,
            Fplus=magnetization.Fplus * factor,
            Fminus=magnetization.Fminus * factor,
        )


class Readout(SequenceOperator):
    def __init__(self, phase_rad=0.0, *, role=0, is_echo=True):
        super().__init__(Attenuate(), Sample(phase_rad, role=role, is_echo=is_echo))


class CustomGRE(SignalModel):
    properties = ("T1", "T2", "M0", "B1", "attenuation")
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
    signal, jac = model.jacobian("attenuation", **tissue)
    torch.testing.assert_close(signal[..., 0], want)
    torch.testing.assert_close(jac[..., 0], -1j * decay)
    model(**tissue).abs().sum().backward()
    torch.testing.assert_close(attenuation.grad, decay)


def test_imported_description_uses_custom_readout():
    description = SequenceDescription.from_operators(
        Excitation(torch.pi / 2), Wait(0.02), Sample()
    )
    model = CustomGRE(description, states=1)
    actual = model(T1=1000.0, T2=100.0, attenuation=0.25)
    torch.testing.assert_close(
        actual, torch.tensor([-0.25j * torch.exp(torch.tensor(-0.2))])
    )
    with pytest.raises(NotImplementedError, match="description cannot represent"):
        model.describe()


def test_equilibrium_and_unsupported_physics():
    m0 = torch.tensor([1.0, 2.0])
    state = EPGMagnetization.equilibrium(m0, states=3)
    assert state.Z.shape == (2, 3)
    torch.testing.assert_close(state.Z[:, 0].real, m0)
    assert state.Fplus.abs().max() == 0
    with pytest.raises(NotImplementedError, match="single-pool"):
        CustomGRE(TE=20)(T1=1000.0, T2=100.0, attenuation=0.5, D=1.0)
    with pytest.raises(ValueError, match="fixed positive repetition"):
        CustomGRE(TE=20)(T1=1000.0, T2=100.0, attenuation=0.5, repetitions="auto")


def test_eager_native_composition_updates_the_public_state():
    tissue = {"T1": torch.tensor(1000.0), "T2": torch.tensor(80.0)}
    state = EPGMagnetization.equilibrium(states=2)
    played = (Excitation(torch.pi / 2) @ Wait(0.04)).apply(state, tissue)
    torch.testing.assert_close(played.Fplus[0], -1j * torch.exp(torch.tensor(-0.5)))
    torch.testing.assert_close(played.Z[0].real, 1 - torch.exp(torch.tensor(-0.04)))


def test_native_and_mixed_graph_agree_in_an_ideal_echo_train():
    from blochsim.operators import CrushedRefocusing

    class Identity(Operator):
        def apply(self, magnetization, tissue):
            return magnetization

    class Echo(SignalModel):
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
        def apply(self, magnetization, tissue):
            state = super().apply(magnetization, tissue)
            return replace(state, Fplus=0.5 * state.Fplus, Fminus=0.5 * state.Fminus)

    class GRE(SignalModel):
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
