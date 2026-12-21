"""Custom EPG and analytical models use the same public consumer contract."""

from dataclasses import replace

import pytest
import torch

from blochsim import (
    ClosedFormModel,
    EPGModel,
    EventHandlers,
    ModelOperator,
    SignalModel,
    Subspace,
)
from blochsim.estimators import PERK, DictionaryMatcher
from blochsim.operators import (
    CrushedRefocusing,
    Excitation,
    IdealInversion,
    Sample,
    SampleEchoCenter,
)
from blochsim.optim import Bounded, SequenceDesign, crlb


class EchoTrain(EPGModel):
    properties = {"T1": None, "T2": None, "B1": 0.9}
    handlers = EventHandlers(
        excitation=Excitation,
        refocusing=CrushedRefocusing,
        readout=SampleEchoCenter,
        inversion=IdealInversion,
    )

    def layout(self, *, flip, ESP):
        parts = [self.handlers.excitation(torch.pi / 2, torch.pi / 2)]
        for angle in torch.deg2rad(torch.as_tensor(flip)):
            parts += [
                self.handlers.wait(ESP * 0.5e-3),
                self.handlers.refocusing(angle),
                self.handlers.wait(ESP * 0.5e-3),
                self.handlers.readout(0.0),
            ]
        return parts


def test_model_declarations_and_instance_policy():
    protocol = dict(flip=torch.full((4,), 150.0), ESP=5.0, T1=1000.0)
    custom = replace(EchoTrain.handlers, readout=Sample)

    class CustomEchoTrain(EchoTrain):
        handlers = custom

    model = CustomEchoTrain(**protocol)
    ordinary = EchoTrain(**protocol)
    assert EchoTrain.handlers.readout is SampleEchoCenter
    assert model.handlers is custom
    assert ordinary.handlers is EchoTrain.handlers
    assert EchoTrain.properties == {"T1": None, "T2": None, "B1": 0.9}
    signal = model(T2=80.0)
    torch.testing.assert_close(signal, model(T2=80.0, B1=0.9))
    assert not torch.equal(signal, model(T2=80.0, B1=1.0))
    ensemble = model(T2=torch.tensor([60.0, 80.0, 100.0]))
    basis = Subspace(ensemble, rank=2)
    assert basis.project(ensemble).shape[-1] == 2
    matcher = DictionaryMatcher(model).fit(T2=torch.tensor([60.0, 80.0, 100.0]))
    assert float(matcher(signal)["T2"]) == pytest.approx(80.0)
    perk = PERK(model, n_features=32, feature_seed=1).fit(
        T2=(60.0, 100.0), samples=100, seed=1
    )
    assert float(perk(signal)["T2"]) == pytest.approx(80.0, abs=10.0)
    operator = ModelOperator(model, "T2", bounds={"T2": (10.0, 300.0)}, amplitude=False)
    torch.testing.assert_close(operator(operator.initial((1,), T2=80.0))[0], signal)
    flip = torch.full((4,), 150.0, requires_grad=True)
    _, jac = model._jacobian(diff=("T2",), T2=80.0, flip=flip)
    cost = crlb(jac).sum()
    (grad,) = torch.autograd.grad(cost, flip)
    assert torch.isfinite(grad).all() and grad.abs().max() > 0

    def objective(flip):
        _, jac = model._jacobian(diff=("T2",), T2=80.0, flip=flip)
        return crlb(jac).sum()

    design = SequenceDesign(objective, flip=Bounded(flip.detach(), 90.0, 180.0))
    result = design.minimize(iterations=2)
    assert torch.isfinite(result.loss).all()
    assert result.loss[-1] <= result.loss[0]


def test_tissue_default_and_fixed_values():
    protocol = dict(flip=torch.full((4,), 150.0), ESP=5.0, T1=1000.0)
    model = EchoTrain(**protocol, T2=90.0, B1=0.8)
    assert set(model.tissue) == {"T1", "T2", "B1"}
    assert set(model.protocol) == {"flip", "ESP"}
    torch.testing.assert_close(model(), EchoTrain(**protocol)(T2=90.0, B1=0.8))
    torch.testing.assert_close(model(T2=80.0), EchoTrain(**protocol)(T2=80.0, B1=0.8))


def test_unimplemented_epg_property_rejected():
    class Unknown(EchoTrain):
        properties = {"T1": None, "T2": None, "arbitrary": None}

    with pytest.raises(ValueError, match="unknown tissue"):
        Unknown(flip=torch.full((4,), 150.0), ESP=5.0)(
            T1=1000.0, T2=80.0, arbitrary=1.0
        )


def test_analytical_model_needs_only_one_hook():
    class Decay(ClosedFormModel):
        properties = {"decay": 80.0}

        def evaluate(self, properties, *, TE):
            p = self._with_contrast_axis(properties, TE)
            return torch.exp(-TE / p["decay"])

    model = Decay(TE=[10.0, 20.0, 40.0])
    assert model._protocol_names == ("TE",)
    assert not hasattr(model, "layout")
    assert not hasattr(EchoTrain, "evaluate")
    assert not hasattr(ClosedFormModel, "_evaluate")
    signal, jac = model._jacobian(diff="decay")
    torch.testing.assert_close(model(), signal)
    torch.testing.assert_close(model.jacobian("decay"), jac)
    torch.testing.assert_close(
        signal, torch.exp(-torch.tensor([10.0, 20.0, 40.0]) / 80.0)
    )
    torch.testing.assert_close(jac, signal * torch.tensor([10.0, 20.0, 40.0]) / 80.0**2)


def test_imported_model_rf_resources():
    protocol = dict(flip=torch.full((4,), 150.0), ESP=5.0, T1=1000.0)
    description = EchoTrain(**protocol)._describe()
    pulse = replace(description.rf_definitions[0], bandwidth_hz=1234.0)
    model = EchoTrain(_description=description, _rf_definitions={0: pulse})
    assert model._describe().rf_definitions[0] == pulse
    other = replace(pulse, bandwidth_hz=2345.0)
    rebound = EchoTrain(_description=description, _rf_definitions={0: other})
    assert rebound._describe().rf_definitions[0] == other
    assert model._describe().rf_definitions[0] == pulse


def test_description_constructor_retains_concrete_model():
    description = EchoTrain(flip=torch.full((4,), 150.0), ESP=5.0)._describe()
    model = EchoTrain(_description=description, states=12)
    assert type(model) is EchoTrain
    assert model.handlers is EchoTrain.handlers
    assert len(model(T1=1000.0, T2=80.0)) == 4
    with pytest.raises(TypeError, match="declare handlers"):
        EchoTrain(_description=description, handlers=EchoTrain.handlers)
    with pytest.raises(TypeError):
        SignalModel(description)
