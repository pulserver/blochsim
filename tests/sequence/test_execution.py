"""Choosing where a simulation runs.

``execution`` decides whether a problem runs as written or is cut into chunks
of voxels, which devices take the chunks, and how wide a chunk is. The tests
split accordingly -- what gets chosen, and whether every route that could be
chosen produces the same numbers.

Deciding reads the free memory on the card, so the size tests pin the reserve
rather than trusting whatever else happens to be resident when they run.
"""

import warnings

import pytest
import torch
from test_offload import _seeds, _volume  # noqa: E402

import blochsim
import blochsim._execution as _policy
from blochsim import _gpu_launch
from blochsim._execution import execution_device
from blochsim.sequence._accelerators import (
    _FLOAT_INPUTS,
    _bytes_per_voxel,
    _choose,
    _run_packed,
    _run_packed_jvp,
    _run_packed_vjp,
    _run_packed_vjp_jvp,
)
from blochsim.sequence._calibration import crossover
from blochsim.sequence._parameters import OUTSIDE_THE_SUBSPACE

STATES = 10
cuda_only = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"
)


def _decide(kind, voxels, **arguments):
    events, prepared, outputs = _volume(voxels)
    with execution_device(**arguments):
        return _choose(kind, prepared, events, outputs, STATES, 1)


def _voxels_worth(kind, share):
    """A volume carrying ``share`` of the work the crossover sits at."""
    events, _prepared, _outputs = _volume(1)
    per_voxel = int(events[1].numel())
    floor = crossover(kind)
    return max(1, int(floor * share / per_voxel))


def test_without_a_block_a_small_call_is_left_where_it_is():
    """The default policy moves nothing that would not repay the move."""
    events, prepared, outputs = _volume(4)
    assert _choose("forward", prepared, events, outputs, STATES, 1) is None


@pytest.mark.parametrize("kind", ["forward", "jvp", "adjoint"])
def test_work_too_small_to_repay_a_launch_runs_where_its_tensors_are(kind):
    """Where that line falls is what the threshold says, so the size is taken
    from it.
    """
    voxels = _voxels_worth(kind, 1 / 8) if torch.cuda.is_available() else 4
    assert _decide(kind, voxels, target="auto") is None


@cuda_only
@pytest.mark.parametrize("kind", ["forward", "jvp", "adjoint"])
def test_work_that_fits_is_shared_evenly_between_the_cards(kind):
    choice = _decide(kind, 4096, target="auto")

    assert choice.devices == tuple(
        torch.device("cuda", index) for index in range(torch.cuda.device_count())
    )
    assert choice.chunk == -(-4096 // len(choice.devices))


@cuda_only
def test_the_forward_pass_needs_more_work_than_the_adjoint_to_leave_the_host():
    """Its arithmetic is cheapest, so a launch takes longest to repay."""
    assert crossover("forward") > crossover("adjoint")


@cuda_only
@pytest.mark.parametrize("kind", ["forward", "jvp", "adjoint"])
def test_work_well_past_the_crossover_goes_to_the_card(kind):
    choice = _decide(kind, _voxels_worth(kind, 8), target="auto")

    assert choice.devices[0].type == "cuda"


def _footprint(kind, voxels):
    events, prepared, outputs = _volume(voxels)
    return _bytes_per_voxel(kind, 1, int(events[1].numel()), outputs, STATES, 1)


@cuda_only
def test_a_volume_larger_than_the_card_is_cut_into_chunks():
    """Reserving everything leaves room for one voxel at a time."""
    free, _total = torch.cuda.mem_get_info(0)
    choice = _decide("forward", 4096, target="auto", reserve_bytes=free)

    assert choice.chunk == 1


@cuda_only
def test_one_even_share_per_card_can_be_demanded_for_a_volume_that_will_not_fit():
    """Better to fail on the allocation than to quietly do something else."""
    free, _total = torch.cuda.mem_get_info(0)
    choice = _decide("forward", 4096, target="cuda", stream=False, reserve_bytes=free)

    assert choice.chunk == 4096


@cuda_only
def test_the_budget_can_be_set_outright():
    choice = _decide(
        "forward", 4096, target="cuda", stream=True, budget_bytes=7 << 20, lanes=3
    )

    assert choice.lanes == 3
    assert choice.chunk == min(4096, (7 << 20) // (3 * _footprint("forward", 4096)))


@cuda_only
def test_the_reserve_is_left_alone():
    """A recon server's product pipeline keeps its own memory resident."""
    free, _total = torch.cuda.mem_get_info(0)
    choice = _decide(
        "forward", 1 << 20, target="cuda", stream=True, reserve_bytes=free // 2
    )

    assert choice.chunk * _footprint("forward", 1) <= free - free // 2


def test_the_host_can_be_demanded_whatever_the_size():
    """A host volume then runs as written, on the host."""
    assert _decide("adjoint", 4096, target="cpu") is None


@cuda_only
def test_a_named_device_is_used_however_small_the_work():
    """Naming one is an instruction, not a hint, so the threshold is skipped."""
    choice = _decide("forward", 4, target="cuda:0")

    assert choice.devices == (torch.device("cuda:0"),)


def test_the_size_of_a_voxel_grows_with_the_pass():
    """The adjoint records a trajectory; the forward pass keeps only a signal."""
    shape = (1, 200, 100, STATES, 1)
    forward = _bytes_per_voxel("forward", *shape)
    jvp = _bytes_per_voxel("jvp", *shape)
    adjoint = _bytes_per_voxel("adjoint", *shape)

    assert forward < jvp < adjoint
    assert adjoint > 10 * jvp


# --- a card without the GPU kernels ---


def _a_card_is_seen(monkeypatch, kernels, cuda="12.6"):
    """torch sees one CUDA device, of a build for ``cuda``, and the GPU kernels load where ``kernels`` is True.

    ``kernels`` may be an exception the load raises instead. The warning the
    policy gives once per process is armed again.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.setattr(_policy, "_WARNED", False)

    def available():
        if isinstance(kernels, Exception):
            raise kernels
        return kernels

    monkeypatch.setattr(_gpu_launch, "available", available)


def test_cuda_is_available_only_where_torch_sees_a_card_and_the_kernels_load(
    monkeypatch,
):
    _a_card_is_seen(monkeypatch, kernels=True)
    assert blochsim.cuda_available()

    _a_card_is_seen(monkeypatch, kernels=False)
    assert not blochsim.cuda_available()


def test_without_a_card_the_kernels_are_not_asked_for(monkeypatch):
    _a_card_is_seen(monkeypatch, kernels=AssertionError("asked"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert not blochsim.cuda_available()


def test_a_gpu_build_for_another_cuda_major_version_is_refused_by_name(monkeypatch):
    mismatch = _gpu_launch.CudaBuildMismatch("install blochsim[cu13].")
    _a_card_is_seen(monkeypatch, kernels=mismatch)

    with pytest.raises(ImportError, match=r"blochsim\[cu13\]"):
        blochsim.cuda_available()


@pytest.mark.parametrize("kind", ["forward", "jvp", "adjoint"])
def test_without_the_gpu_kernels_work_past_the_crossover_stays_on_the_host(
    monkeypatch, kind
):
    """A CUDA build of torch with no GPU kernels beside it runs the CPU kernels."""
    _a_card_is_seen(monkeypatch, kernels=False)

    with pytest.warns(RuntimeWarning, match=r'pip install "blochsim\[cu12\]"'):
        assert _decide(kind, _voxels_worth(kind, 8), target="auto") is None


def test_the_missing_gpu_kernels_are_warned_of_once(monkeypatch):
    _a_card_is_seen(monkeypatch, kernels=False)
    voxels = _voxels_worth("forward", 8)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            assert _decide("forward", voxels, target="auto") is None

    assert len([w for w in caught if w.category is RuntimeWarning]) == 1


def test_a_gpu_build_for_another_cuda_major_version_keeps_host_work_on_the_host(
    monkeypatch,
):
    mismatch = _gpu_launch.CudaBuildMismatch("install blochsim[cu13].")
    _a_card_is_seen(monkeypatch, kernels=mismatch)

    with pytest.warns(RuntimeWarning, match=r"blochsim\[cu13\]"):
        assert _decide("forward", _voxels_worth("forward", 8), target="auto") is None


def test_with_the_gpu_kernels_work_past_the_crossover_goes_to_the_card(monkeypatch):
    _a_card_is_seen(monkeypatch, kernels=True)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        choice = _decide(
            "forward", _voxels_worth("forward", 8), target="auto", budget_bytes=1 << 30
        )

    assert choice.devices == (torch.device("cuda", 0),)


def test_without_the_gpu_kernels_a_host_simulation_past_the_crossover_runs(
    monkeypatch,
):
    """The answer is the CPU kernels', whatever card torch reports."""
    voxels = _voxels_worth("forward", 8)
    events, prepared, outputs = _volume(voxels)
    expected = _run_packed(prepared, events, STATES, outputs, 0, real_axis=1)
    _a_card_is_seen(monkeypatch, kernels=False)

    with pytest.warns(RuntimeWarning):
        actual = _run_packed(prepared, events, STATES, outputs, 0, real_axis=1)

    assert actual.device.type == "cpu"
    assert torch.equal(actual, expected)


# --- every route has to agree ---


_INSIDE_THE_SUBSPACE = tuple(
    position not in OUTSIDE_THE_SUBSPACE for position in range(len(_FLOAT_INPUTS))
)


def _all_four(prepared, events, outputs, seeds, cotangent):
    tissue_seed, event_seed = seeds
    return (
        _run_packed(prepared, events, STATES, outputs, 0, real_axis=1),
        _run_packed_jvp(
            prepared, events, tissue_seed, event_seed, STATES, outputs, 0, real_axis=1
        ),
        _run_packed_vjp_jvp(
            prepared,
            events,
            (*tissue_seed, *event_seed),
            cotangent,
            STATES,
            outputs,
            0,
            real_axis=1,
        ),
        # The route autograd takes for a plain backward. It settles its own
        # real axis rather than being handed one, from what the caller says it
        # will read -- so leaving the four out is how it reaches the same
        # subspace the pass above was told to take.
        _run_packed_vjp(
            prepared, events, cotangent, STATES, outputs, 0, _INSIDE_THE_SUBSPACE
        ),
    )


@cuda_only
@pytest.mark.parametrize(
    "arguments",
    [
        {"target": "auto"},
        {"target": "cpu"},
        {"target": "cuda:0"},
        {"target": "cuda", "stream": False},
        {"target": "cuda", "stream": True, "budget_bytes": 1 << 20},
    ],
    ids=["auto", "cpu", "named", "one-share", "chunked"],
)
def test_every_route_gives_the_same_answer(arguments):
    voxels = 3000
    events, prepared, outputs = _volume(voxels)
    seeds = _seeds(events, prepared, 1)
    generator = torch.Generator().manual_seed(7)
    cotangent = torch.randn(
        (voxels, outputs), generator=generator, dtype=torch.complex64
    )
    expected = _all_four(prepared, events, outputs, seeds, cotangent)
    with execution_device(**arguments):
        actual = _all_four(prepared, events, outputs, seeds, cotangent)

    for reference, result in zip(expected[:2], actual[:2], strict=True):
        assert result.device == reference.device
        assert ((reference - result).abs().max() / reference.abs().max()) < 1e-5
    # The fourth route is compared on the gradients it was told the caller
    # would read: leaving four out is what lets a device run take the reduced
    # kernel, and a host run computes them anyway.
    wanted_expected = tuple(
        gradient
        for gradient, asked in zip(expected[3], _INSIDE_THE_SUBSPACE, strict=True)
        if asked
    )
    wanted_actual = tuple(
        gradient
        for gradient, asked in zip(actual[3], _INSIDE_THE_SUBSPACE, strict=True)
        if asked
    )
    for side, other in zip(
        (*expected[2], wanted_expected), (*actual[2], wanted_actual), strict=True
    ):
        for reference, result in zip(side, other, strict=True):
            scale = reference.abs().max()
            if scale == 0:
                assert result.abs().max() == 0
                continue
            assert ((reference - result).abs().max() / scale) < 1e-4


@cuda_only
def test_a_device_resident_call_can_be_forced_back_to_the_host():
    """Forcing the host means running there, wherever the tensors started."""
    events, prepared, outputs = _volume(3000)
    device_events = tuple(value.cuda() for value in events)
    device_tissue = tuple(value.cuda() for value in prepared)
    expected = _run_packed(prepared, events, STATES, outputs, 0, real_axis=1)
    with execution_device("cpu"):
        actual = _run_packed(
            device_tissue, device_events, STATES, outputs, 0, real_axis=1
        )

    # The answer comes back where the caller's tensors live.
    assert actual.device.type == "cuda"
    assert ((expected - actual.cpu()).abs().max() / expected.abs().max()) < 1e-5


# --- the block itself ---


def test_an_empty_device_list_is_refused():
    with pytest.raises(ValueError, match="at least one device"):
        with execution_device([]):
            pass


def test_a_device_that_is_neither_cuda_nor_the_host_is_refused():
    with pytest.raises(ValueError, match="CUDA devices or 'cpu'"):
        with execution_device(["meta"]):
            pass


@pytest.mark.parametrize("arguments", [{"lanes": 0}, {"budget_bytes": 0}])
def test_nonsense_settings_are_refused(arguments):
    with pytest.raises(ValueError):
        with execution_device("cuda", **arguments):
            pass


def test_naming_the_host_as_a_device_means_the_host():
    with execution_device(["cpu"]):
        assert _policy._EXECUTION.target == "cpu"


def test_the_previous_setting_comes_back_after_a_failure():
    with pytest.raises(RuntimeError):
        with execution_device("cpu"):
            raise RuntimeError("boom")

    assert _policy._EXECUTION is _policy._DEFAULT


def test_blocks_nest():
    with execution_device("cpu"):
        with execution_device("auto"):
            assert _policy._EXECUTION.target == "auto"
        assert _policy._EXECUTION.target == "cpu"
    assert _policy._EXECUTION is _policy._DEFAULT


def test_the_policy_outside_any_block_is_auto():
    assert _policy.policy().target == "auto"
