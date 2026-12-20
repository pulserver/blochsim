"""The model interfaces and constructor-first application API."""

import inspect
from dataclasses import replace

import pytest
import torch

import blochsim
from blochsim import ClosedFormModel, EPGModel, SignalModel, Subspace
from blochsim.estimators import DictionaryMatcher
from blochsim.magnetization import EPGMagnetization
from blochsim.models import FSEModel, SpinEchoModel
from blochsim.operators import Excitation, Operator, Wait
from blochsim.pulses import RFWaveform, SpinorRotation


def test_model_hierarchy_and_public_methods():
    for abstract in (SignalModel, EPGModel, ClosedFormModel):
        assert inspect.isabstract(abstract)
    assert issubclass(SpinEchoModel, ClosedFormModel)
    assert issubclass(FSEModel, EPGModel)
    for model in (SpinEchoModel, FSEModel):
        for name in ("bind", "describe", "evaluate", "jacobian", "played"):
            assert not hasattr(model, name)
    assert not hasattr(SpinEchoModel, "layout")
    assert len(blochsim.simulators.__all__) == 26


def test_constructor_based_application():
    model = FSEModel(flip=[150.0] * 4, ESP=5.0, T1=1000.0)
    grid = torch.tensor([40.0, 80.0, 120.0])
    dictionary = model(T2=grid)
    basis = Subspace(dictionary, rank=2)
    torch.testing.assert_close(Subspace.from_basis(basis.basis).basis, basis.basis)
    matcher = DictionaryMatcher(model, T2=grid, rank=2)
    measurements = model(T2=grid)
    torch.testing.assert_close(matcher(measurements)["T2"], grid)
    projected = matcher.subspace.project(measurements)
    torch.testing.assert_close(matcher(projected, coefficients=True)["T2"], grid)


def test_native_composition_and_rf_resources():
    state = EPGMagnetization(m0=2.0, states=2)
    tissue = {"T1": torch.tensor(1000.0), "T2": torch.tensor(80.0)}
    composed = Operator(Excitation(torch.pi / 2), Wait(0.04))
    actual = composed(state, tissue)
    expected = (Excitation(torch.pi / 2) @ Wait(0.04))(state, tissue)
    torch.testing.assert_close(actual.Fplus, expected.Fplus)
    torch.testing.assert_close(actual.Z, expected.Z)
    torch.testing.assert_close(replace(actual, Z=state.Z).Z, state.Z)
    pulse = RFWaveform(torch.ones(10), dwell_s=1e-5)
    assert pulse.channel_count == 1
    a, b = SpinorRotation(torch.full((10,), torch.pi / 20 + 0j))(torch.zeros(1))
    torch.testing.assert_close(
        a.abs().square() + b.abs().square(), torch.ones_like(a.real)
    )


def test_raw_adc_result_is_explicit():
    model = FSEModel(flip=[150.0] * 4, ESP=5.0, T1=1000.0)
    result = model(T2=80.0, return_result=True)
    assert result.time_us.numel() == result.signal.shape[-1] == 4
    with pytest.raises(ValueError, match="mutually exclusive"):
        model(T2=80.0, return_result=True, diff="T2")
