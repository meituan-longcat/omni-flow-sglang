"""Unit tests for cohesive direct decode admission and external mamba strategy."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.srt.arg_groups.model_override_base import mamba_extra_buffer_of
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.integration.direct_decode import can_admit_direct_decode
from sglang.srt.managers.scheduler import Scheduler


def _make_req(
    *,
    rid="req-1",
    prefix_len=128,
    extend_len=1,
    max_new_tokens=64,
    return_logprob=False,
    multimodal_inputs=None,
    holds_kv=False,
):
    fill_ids = list(range(100, 100 + prefix_len + extend_len))
    req = SimpleNamespace(
        rid=rid,
        prefix_len=prefix_len,
        extend_len=extend_len,
        extend_end=prefix_len + extend_len,
        is_chunked=0,
        kv=SimpleNamespace(holds_kv=holds_kv),
        sampling_params=SimpleNamespace(max_new_tokens=max_new_tokens),
        return_logprob=return_logprob,
        return_hidden_states=False,
        return_routed_experts=False,
        return_sampling_mask=False,
        input_embeds=None,
        multimodal_inputs=multimodal_inputs,
        positional_embed_overrides=None,
        grammar=None,
        beam_group=None,
        lora_id=None,
        mamba_branching_seqlen=None,
        swa_branching_seqlen=None,
        origin_input_ids=fill_ids,
        retracted_stain=False,
        already_computed=0,
        cached_tokens=0,
        cached_tokens_device=0,
        cached_tokens_host=0,
        cached_tokens_storage=0,
        _cache_breakdown_computed=False,
        storage_hit_length=0,
        storage_hit_start=0,
        host_hit_is_storage=False,
        is_retracted=False,
        get_fill_ids=lambda: fill_ids,
        materialized_host_hit_len=lambda: 0,
    )
    return req


def _make_scheduler(
    *,
    external_slots=True,
    has_decode_graph=True,
    has_mamba_pool=False,
    preserves_state=True,
    request_cache=None,
    page_size=64,
    disaggregation_mode=DisaggregationMode.NULL,
):
    sched = Scheduler.__new__(Scheduler)
    sched.dllm_config = None
    sched.disaggregation_mode = disaggregation_mode
    sched.spec_algorithm = SimpleNamespace(is_none=lambda: True)
    sched.chunked_reqs = []
    sched.model_config = SimpleNamespace(is_encoder_decoder=False, vocab_size=32000)
    sched.enable_lora = False
    sched.enable_hierarchical_cache = False
    sched.enable_unified_cache_external_linker = False
    sched.enable_hisparse = False
    sched.page_size = page_size
    state_slots = SimpleNamespace(
        requires_request_slots=external_slots,
        preserves_request_state=lambda _req: preserves_state,
    )
    sched.token_to_kv_pool_allocator = SimpleNamespace(
        requires_request_slots=external_slots,
        state=SimpleNamespace(slots=state_slots),
    )
    sched.req_to_token_pool = SimpleNamespace(
        mamba_pool=object() if has_mamba_pool else None
    )
    sched.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            prefill_aware_swa=False,
            decode_cuda_graph_runner=object() if has_decode_graph else None,
            request_cache=request_cache,
        )
    )
    return sched


def _empty_running_batch():
    return SimpleNamespace(is_empty=lambda: True, reqs=[])


def _active_running_batch(*, penalty=False, return_logprob=False):
    return SimpleNamespace(
        is_empty=lambda: False,
        is_prefill_only=False,
        return_logprob=return_logprob,
        has_grammar=False,
        return_hidden_states=False,
        reqs=[SimpleNamespace(beam_group=None)],
        sampling_info=SimpleNamespace(
            penalizer_orchestrator=SimpleNamespace(is_required=penalty)
        ),
    )


@pytest.fixture
def _runtime_ctx():
    parallel = SimpleNamespace(pp_size=1, dcp_enabled=False)
    exec_ctx = SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=False),
        features=SimpleNamespace(enable_encoder_swa_bounded_replay=False),
        mamba=SimpleNamespace(enable_mamba_extra_buffer=False),
    )
    with (
        patch(
            "sglang.srt.integration.direct_decode.get_parallel", return_value=parallel
        ),
        patch("sglang.srt.integration.direct_decode.get_exec", return_value=exec_ctx),
        patch(
            "sglang.srt.integration.direct_decode.is_cp_sharded_padded",
            return_value=False,
        ),
    ):
        yield


def test_can_admit_direct_decode_accepts_single_token_cached_prefix(_runtime_ctx):
    sched = _make_scheduler(
        external_slots=True, has_mamba_pool=True, preserves_state=True
    )
    req = _make_req(prefix_len=512, extend_len=1)
    assert can_admit_direct_decode(sched, [req], _empty_running_batch())
    assert can_admit_direct_decode(sched, [req], _active_running_batch())


def test_can_admit_direct_decode_rejects_ineligible_cases(_runtime_ctx):
    sched = _make_scheduler(external_slots=True)
    # Multi-token prefill
    assert not can_admit_direct_decode(
        sched, [_make_req(prefix_len=128, extend_len=2)], _empty_running_batch()
    )
    # Cold prompt (no cached prefix)
    assert not can_admit_direct_decode(
        sched, [_make_req(prefix_len=0, extend_len=1)], _empty_running_batch()
    )
    # Prefill-only request (max_new_tokens == 0)
    assert not can_admit_direct_decode(
        sched,
        [_make_req(prefix_len=128, extend_len=1, max_new_tokens=0)],
        _empty_running_batch(),
    )
    # Logprobs or multimodal inputs
    assert not can_admit_direct_decode(
        sched,
        [_make_req(prefix_len=128, extend_len=1, return_logprob=True)],
        _empty_running_batch(),
    )
    assert not can_admit_direct_decode(
        sched,
        [_make_req(prefix_len=128, extend_len=1, multimodal_inputs=object())],
        _empty_running_batch(),
    )
    # Running batch with penalizer or logprobs
    assert not can_admit_direct_decode(
        sched,
        [_make_req(prefix_len=128, extend_len=1)],
        _active_running_batch(penalty=True),
    )
    # External mamba state with prefix_len > 0 restores its checkpoint natively
    # before forward (even when preserves_request_state is False, e.g. PD decode)
    sched_pd_mamba = _make_scheduler(
        external_slots=True, has_mamba_pool=True, preserves_state=False
    )
    assert can_admit_direct_decode(
        sched_pd_mamba,
        [_make_req(prefix_len=128, extend_len=1)],
        _empty_running_batch(),
    )
    # RequestCache with custom input_keys or feedback_keys (e.g. MRoPE / TTS)
    sched_rc = _make_scheduler(
        request_cache=SimpleNamespace(feedback_keys=(), input_keys=("mrope_positions",))
    )
    assert not can_admit_direct_decode(
        sched_rc, [_make_req(prefix_len=128, extend_len=1)], _empty_running_batch()
    )
    # Vanilla internal allocator: reject internal mamba pool or unaligned partial radix page
    sched_vanilla_mamba = _make_scheduler(external_slots=False, has_mamba_pool=True)
    assert not can_admit_direct_decode(
        sched_vanilla_mamba,
        [_make_req(prefix_len=128, extend_len=1)],
        _empty_running_batch(),
    )
    sched_vanilla_paged = _make_scheduler(external_slots=False, page_size=64)
    assert not can_admit_direct_decode(
        sched_vanilla_paged,
        [_make_req(prefix_len=100, extend_len=1)],
        _empty_running_batch(),
    )
    assert can_admit_direct_decode(
        sched_vanilla_paged,
        [_make_req(prefix_len=128, extend_len=1)],
        _empty_running_batch(),
    )
    # No decode CUDA graph captured
    sched_no_graph = _make_scheduler(has_decode_graph=False)
    assert not can_admit_direct_decode(
        sched_no_graph, [_make_req(prefix_len=128, extend_len=1)], _empty_running_batch()
    )
    # PD Prefill role must stay on extend
    sched_prefill = _make_scheduler(disaggregation_mode=DisaggregationMode.PREFILL)
    assert not can_admit_direct_decode(
        sched_prefill, [_make_req(prefix_len=128, extend_len=1)], _empty_running_batch()
    )
    # Deterministic inference requires cold and cached-prefix paths to stay in the
    # same forward mode/kernels for bitwise parity.
    det_exec = SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=True),
        features=SimpleNamespace(enable_encoder_swa_bounded_replay=False),
        mamba=SimpleNamespace(enable_mamba_extra_buffer=False),
    )
    with patch(
        "sglang.srt.integration.direct_decode.get_exec", return_value=det_exec
    ):
        assert not can_admit_direct_decode(
            sched,
            [_make_req(prefix_len=128, extend_len=1)],
            _empty_running_batch(),
        )


def test_external_kv_cache_disables_internal_mamba_extra_buffer():
    cfg_internal = SimpleNamespace(
        disable_radix_cache=False,
        mamba_radix_cache_strategy="extra_buffer",
        disaggregation_mode="null",
        disaggregation_decode_enable_radix_cache=False,
        decode_state_free_radix_default=False,
    )
    assert mamba_extra_buffer_of(cfg_internal) is True
    cfg_external = SimpleNamespace(**vars(cfg_internal), enable_omni_kv_cache=True)
    assert mamba_extra_buffer_of(cfg_external) is False
