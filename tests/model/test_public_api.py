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


def test_model_hierarchy_and_public_methods():
    for abstract in (SignalModel, EPGModel, ClosedFormModel):
        assert inspect.isabstract(abstract)
    assert issubclass(SpinEchoModel, ClosedFormModel)
    assert issubclass(FSEModel, EPGModel)
    for model in (SpinEchoModel, FSEModel):
        for name in ("bind", "describe", "played"):
            assert not hasattr(model, name)
    assert hasattr(SpinEchoModel, "evaluate")
    assert not hasattr(FSEModel, "evaluate")
    assert not hasattr(SpinEchoModel, "layout")
    assert len(blochsim.simulators.__all__) == 26


def test_constructor_based_application():
    model = FSEModel(flip=[150.0] * 4, ESP=5.0, T1=1000.0)
    grid = torch.tensor([40.0, 80.0, 120.0])
    dictionary = model(T2=grid)
    basis = Subspace(dictionary, rank=2)
    torch.testing.assert_close(Subspace(basis=basis.basis).basis, basis.basis)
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
    shaped = Excitation(torch.pi / 2, waveform=torch.ones(10), dwell_s=1e-5)
    torch.testing.assert_close(
        shaped(state, tissue).Fplus, Excitation(torch.pi / 2)(state, tissue).Fplus
    )


def test_raw_adc_result_is_explicit():
    model = FSEModel(flip=[150.0] * 4, ESP=5.0, T1=1000.0)
    result = blochsim.SimulationResult(model, T2=80.0)
    assert result.time_us.numel() == result.signal.shape[-1] == 4
    with pytest.raises(TypeError):
        model(T2=80.0, return_result=True)
    expected = model._jacobian("T2", T2=80.0)[1]
    torch.testing.assert_close(model.jacobian("T2", T2=80.0), expected)


def test_equilibrium_accepts_integer_magnetization_and_adds_orders():
    state = EPGMagnetization(m0=torch.tensor([1, 2]), states=3)

    expected = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    torch.testing.assert_close(state.Z.real, expected.to(state.Z.real.dtype))
    torch.testing.assert_close(state.Z.imag, torch.zeros_like(state.Z.imag))
    torch.testing.assert_close(state.Fplus, torch.zeros_like(state.Z))
    torch.testing.assert_close(state.Fminus, torch.zeros_like(state.Z))
    assert state.pool_names == ("water",)


@pytest.mark.parametrize("states", [0, -1, 1.5])
def test_equilibrium_requires_positive_integer_states(states):
    with pytest.raises(ValueError, match="states must be a positive integer"):
        EPGMagnetization(states=states)


def test_explicit_magnetization_requires_all_three_tensors():
    with pytest.raises(ValueError, match="provide all three magnetization tensors"):
        EPGMagnetization(Fplus=torch.zeros(2, dtype=torch.complex64))


def test_rf_waveform_resources_are_local_to_each_operator():
    from blochsim.sequence._description import ideal_rf_definition, rf_definition

    wave = torch.hann_window(40)
    definition = rf_definition(wave, dwell_s=1e-5, bandwidth_hz=2000.0, definition_id=1)

    class ShapedExcitation(Excitation):
        def __init__(self, *args, **kwargs):
            super().__init__(
                *args, waveform=wave, dwell_s=1e-5, bandwidth_hz=2000.0, **kwargs
            )

    class ShapedTrain(FSEModel):
        handlers = replace(FSEModel.handlers, excitation=ShapedExcitation)

    class ReferenceExcitation(Excitation):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, _definition_id=1, **kwargs)

    class ReferenceTrain(FSEModel):
        handlers = replace(FSEModel.handlers, excitation=ReferenceExcitation)
        _rf_definitions = {0: ideal_rf_definition(), 1: definition}

    params = dict(flip=[150.0] * 4, ESP=5.0, T1=1000.0, T2=80.0, _across_slice=21)
    model = ShapedTrain(**params)
    described = model._describe(flip=params["flip"], ESP=params["ESP"])
    assert described.events[0].rf_definition_id != 0
    assert (
        described.rf_definitions[described.events[0].rf_definition_id].bandwidth_hz
        == 2000.0
    )
    torch.testing.assert_close(model(), ReferenceTrain(**params)())
    assert not torch.allclose(model(), FSEModel(**params)())


def test_rf_waveforms_are_resolved_at_the_description_raster():
    from blochsim.sequence._description import (
        SequenceDescription,
        _resolve_operator_resources,
    )

    wave = torch.ones(10)
    event = Excitation(1.0, waveform=wave, dwell_s=1e-5)._emit(0.0)[0]
    from blochsim.sequence._description import ideal_rf_definition

    desc = SequenceDescription(
        0, 1000, (event,), {0: ideal_rf_definition()}, rf_raster_time_s=2e-6
    )
    resolved = _resolve_operator_resources(desc)
    definition = resolved.rf_definitions[resolved.events[0].rf_definition_id]
    reference = _resolve_operator_resources(replace(desc, rf_raster_time_s=1e-6))
    other = reference.rf_definitions[reference.events[0].rf_definition_id]
    # The physical duration is unchanged when the acquisition raster changes.
    assert definition.sample_durations(rf_raster_time_s=2e-6).sum() == pytest.approx(
        other.sample_durations(rf_raster_time_s=1e-6).sum()
    )


def test_model_rejects_removed_settings():
    for name in ("pulse", "shims", "properties", "tissue_defaults", "execution_device"):
        with pytest.raises(TypeError):
            FSEModel(**{name: None})
        with pytest.raises(TypeError):
            FSEModel(flip=[150.0] * 4, ESP=5.0, T1=1000.0, T2=80.0)(**{name: None})


def test_operator_shims_keep_native_and_custom_graphs_equivalent():
    from blochsim.operators import Sample, Wait

    class Identity(Operator):
        def __call__(self, magnetization, tissue):
            return magnetization

    class ShapedEPG(EPGModel):
        properties = {"T1": None, "T2": None, "B1": None, "B1phase": None}
        states = 2

        def layout(self, *, shim, mixed=False):
            rf = Excitation(0.7, waveform=torch.ones(5), dwell_s=1e-5, shim=shim)
            return [rf, Wait(0.005), *([Identity()] if mixed else []), Sample()]

    tissue = dict(
        T1=1000.0,
        T2=80.0,
        B1=torch.tensor([[0.7, 0.9], [0.2, 0.1]]),
        B1phase=torch.zeros(2, 2),
    )
    weights = torch.tensor([1 + 0j, 0.5 + 0.2j], requires_grad=True)
    model = ShapedEPG()
    native = model(shim=weights, **tissue)
    mixed = model(shim=weights, mixed=True, **tissue)
    torch.testing.assert_close(native, mixed, atol=1e-5, rtol=1e-5)
    (native_grad,) = torch.autograd.grad(native.abs().sum(), weights)
    (mixed_grad,) = torch.autograd.grad(mixed.abs().sum(), weights)
    torch.testing.assert_close(native_grad, mixed_grad, atol=1e-5, rtol=1e-5)


def test_slice_grid_on_operator_matches_native_integration():
    waveform = torch.hann_window(60)

    class Selective(Excitation):
        def __init__(self, *args, **kwargs):
            super().__init__(
                *args,
                waveform=waveform,
                bandwidth_hz=2000.0,
                dwell_s=1e-5,
                **kwargs,
            )

    class Integrated(Selective):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, slice_samples=21, **kwargs)

    class CentreTrain(FSEModel):
        handlers = replace(FSEModel.handlers, excitation=Selective)

    class IntegratedTrain(FSEModel):
        handlers = replace(FSEModel.handlers, excitation=Integrated)

    params = dict(flip=[150.0] * 4, ESP=5.0, T1=1000.0, T2=80.0)
    integrated = IntegratedTrain(**params)
    centre = CentreTrain(**params)
    torch.testing.assert_close(integrated(), centre(_across_slice=21))
    torch.testing.assert_close(
        integrated.jacobian("T2"), centre.jacobian("T2", _across_slice=21)
    )
    assert not torch.allclose(integrated(), centre())
    with pytest.raises(TypeError, match="configure RF integration"):
        centre(across_slice=21)


def test_constructor_device_is_not_silently_discarded():
    with pytest.raises(RuntimeError, match="device"):
        FSEModel(device="not-a-device")
    model = FSEModel(device="cpu", flip=[150.0] * 4, ESP=5.0, T1=1000.0, T2=80.0)
    assert model().device.type == "cpu"


def test_invalid_closed_form_execution_is_refused():
    with pytest.raises(RuntimeError, match="device"):
        SpinEchoModel(execution="not-a-device")
    with pytest.raises(RuntimeError, match="device"):
        SpinEchoModel(TE=5, T1=1000, T2=80, TR=1000)(execution="not-a-device")


def test_model_constructor_and_jacobian_contract():
    assert tuple(inspect.signature(EPGModel).parameters) == ("states", "values")
    assert tuple(inspect.signature(SignalModel.__call__).parameters) == (
        "self",
        "device",
        "values",
    )
    model = FSEModel(flip=[150.0] * 4, ESP=5.0, T1=1000.0, T2=80.0, states=12)
    assert model.properties == {"T1": None, "T2": None, "M0": 1.0, "B1": 1.0}
    assert set(model.tissue) == {"T1", "T2"}
    assert set(model.protocol) == {"flip", "ESP"}
    for name in (
        "bound",
        "variables",
        "tissue_defaults",
        "record",
        "repetitions",
        "across_slice",
        "lineshape",
    ):
        assert not hasattr(model, name)
    with pytest.raises(TypeError, match="jacobian"):
        model(diff="T2")
    jacobian = model.jacobian("T1", "T2")
    torch.testing.assert_close(jacobian, model._jacobian(("T1", "T2"))[1])
    with pytest.raises(ValueError, match="at least one"):
        model.jacobian()
    with pytest.raises(TypeError, match="constructing"):
        model(states=16)


def test_shared_gradient_calibration_and_conflicting_grids():
    from blochsim.operators import Sample, ShiftOrder

    class Shifted(EPGModel):
        states = 2

        def layout(self, *, clash=False):
            return [
                Excitation(0.7),
                ShiftOrder(dephasing_rad=3.0),
                ShiftOrder(dephasing_rad=4.0 if clash else 3.0),
                Sample(),
            ]

    assert Shifted()._describe().crusher_dephasing_rad == 3.0
    with pytest.raises(ValueError, match="shared EPG order"):
        Shifted()._describe(clash=True)

    class Profiles(EPGModel):
        states = 2

        def layout(self):
            return [
                Excitation(0.7, slice_samples=3),
                Excitation(0.7, slice_samples=5),
                Sample(),
            ]

    with pytest.raises(ValueError, match="shared slice sampling grid"):
        Profiles()(T1=1000.0, T2=80.0)


def test_public_result_and_derivative_device_arguments():
    model = SpinEchoModel(TE=5.0, TR=1000.0, T1=1000.0, T2=80.0)
    torch.testing.assert_close(model(device="cpu"), model())
    torch.testing.assert_close(model.jacobian("T2", device="cpu"), model.jacobian("T2"))
    with pytest.raises(TypeError, match="requires an EPGModel"):
        blochsim.SimulationResult(model)
    with pytest.raises(ValueError, match="single CUDA device or 'cpu'"):
        SpinEchoModel(execution=["cpu", "cpu"])


def test_static_rf_resources_accept_real_shims_and_refuse_invalid_resources():
    from blochsim.sequence._description import (
        SequenceDescription,
        _resolve_operator_resources,
        ideal_rf_definition,
    )

    def describe(waveform, shim):
        event = Excitation(1.0, waveform=waveform, dwell_s=1e-5, shim=shim)._emit(0.0)[
            0
        ]
        return _resolve_operator_resources(
            SequenceDescription(0, 1000, (event,), {0: ideal_rf_definition()})
        )

    real = describe([1.0] * 5, [1.0, 0.5])
    complex_ = describe(torch.ones(5), [1.0 + 0j, 0.5 + 0j])
    a, b = (
        tuple(real.shim_definitions.values())[0],
        tuple(complex_.shim_definitions.values())[0],
    )
    torch.testing.assert_close(a.magnitudes, b.magnitudes)
    torch.testing.assert_close(a.phases_rad, b.phases_rad)
    with pytest.raises(ValueError, match="one complex weight"):
        describe([1.0] * 5, [])
    with pytest.raises(ValueError, match="prepare static RF waveforms"):
        torch.func.jvp(
            lambda wave: describe(wave, [1.0]), (torch.ones(5),), (torch.ones(5),)
        )


def test_ideal_inversion_does_not_require_a_transmit_shim():
    from blochsim.operators import IdealInversion, Sample

    class Prepared(EPGModel):
        properties = {
            "T1": None,
            "T2": None,
            "B1": None,
            "B1phase": None,
            "inv_efficiency": 1.0,
        }

        def layout(self, *, prepared):
            return [
                *([IdealInversion()] if prepared else []),
                Excitation(0.7, shim=(1 + 0j, 0.5 + 0.2j)),
                Sample(),
            ]

    model = Prepared(states=1)
    tissue = dict(
        T1=torch.tensor([1000.0, 1000.0]),
        T2=80.0,
        B1=torch.tensor([[0.7, 0.9], [0.2, 0.1]]),
        B1phase=torch.zeros(2, 2),
    )
    unprepared = model(prepared=False, **tissue)
    inverted = model(prepared=True, inv_efficiency=-0.4, **tissue)
    torch.testing.assert_close(inverted, 0.4 * unprepared)
