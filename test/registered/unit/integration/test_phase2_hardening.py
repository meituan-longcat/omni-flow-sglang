"""Regression tests for SGLang v1.0.0 Phase 2 hardening fixes."""

from __future__ import annotations

import gc
from types import SimpleNamespace
import pytest
import torch


def test_ple_pinned_host_table_storage_survives_shell_gc_and_unregisters_before_free():
    from sglang.srt.models.qwen4_exp_ple_table import (
        _PinnedMmapOwner,
        allocate_ple_host_table,
    )

    if not torch.cuda.is_available():
        pytest.skip("CUDA required to verify cudaHostRegister/cudaHostUnregister lifetime")

    close_order = []
    orig_close = _PinnedMmapOwner.close

    def tracked_close(self):
        had_mm = self._mm is not None
        had_reg = self._registered
        orig_close(self)
        if had_reg:
            close_order.append(("unregistered_with_live_mm", had_mm))

    _PinnedMmapOwner.close = tracked_close
    try:
        table = allocate_ple_host_table((16, 32), torch.bfloat16, backend="pinned")
        assert table.shape == (16, 32)
        assert table.dtype == torch.bfloat16
        assert table.is_pinned()
        table.fill_(3.5)

        # Create both a slice view and an nn.Parameter sharing the same StorageImpl.
        view = table[4:8]
        param = torch.nn.Parameter(table, requires_grad=False)

        # Deleting the original Python Tensor shell must NOT unregister the host pages.
        del table
        gc.collect()
        assert close_order == []
        assert view.is_pinned()
        assert param.is_pinned()
        assert torch.all(view == 3.5)

        # Deleting one view while Parameter still holds storage must still stay pinned.
        del view
        gc.collect()
        assert close_order == []
        assert param.is_pinned()

        # Only when the final holder drops should cudaHostUnregister run before munmap.
        del param
        gc.collect()
        assert close_order == [("unregistered_with_live_mm", True)]
    finally:
        _PinnedMmapOwner.close = orig_close


def test_bind_compressed_index_key_cache_passes_unprojected_group_and_validates_capacity(monkeypatch):
    from sglang.srt.integration import external_pool

    registered_calls = []

    class _FakeDraftCache:
        enable_omni_kv_cache = True
        kv_page_stripe = None

        def register_token_plane_params(self, name, **kwargs):
            registered_calls.append((name, kwargs))
            pages = kwargs["page_count"]
            page_size = kwargs["page_size"]
            bytes_per_token = kwargs["post_shape"][0]
            return (
                torch.zeros(
                    (pages + 1) * page_size * bytes_per_token,
                    dtype=torch.uint8,
                    device="cpu",
                ),
                pages,
            )

    fake_cache = _FakeDraftCache()
    monkeypatch.setattr(external_pool, "initialized_external_cache", lambda: fake_cache)

    full_pool = SimpleNamespace(
        external_physical_token_capacity=192,
        page_size=64,
        size=128,
        external_resource_group="draft:full",
    )
    qsa_pool = SimpleNamespace(
        full_kv_pool=full_pool,
        qsa_compress_ratio=4,
        qsa_compressed_dtype=torch.bfloat16,
        qsa_index_kv_heads=2,
        qsa_index_head_dim=16,
        qsa_compressed_capacity=48,  # (128 + 64) // 4
        device="cpu",
    )
    views = external_pool.bind_compressed_index_key_cache(qsa_pool, [0])
    assert len(views) == 1
    assert views[0].shape == (48, 2, 16)
    # Must pass unprojected "full" to register_token_plane_params so draft namespace isn't doubled.
    assert registered_calls[0][1]["resource_group"]["group_id"] == "full"
    # Padding view bookkeeping must retain the projected "draft:full" group_id.
    assert fake_cache._native_padding_views[0][0] == "draft:full"

    # Widened/mismatched capacity (e.g. shard_size=2) must fail clearly instead of shape crash.
    qsa_bad = SimpleNamespace(**{**qsa_pool.__dict__, "qsa_compressed_capacity": 96})
    with pytest.raises(ValueError, match="differs from mapped full KV pool capacity"):
        external_pool.bind_compressed_index_key_cache(qsa_bad, [0])


def test_merge_output_extra_infos_combines_legacy_and_native_rows():
    from sglang.srt.integration.metadata import merge_output_extra_infos

    merged = merge_output_extra_infos(
        [{"legacy": 1}, None],
        [None, {"native": 2}],
        2,
    )
    assert merged == [{"legacy": 1}, {"native": 2}]
    assert merge_output_extra_infos(None, [{"only_native": 3}], 1) == [{"only_native": 3}]
    assert merge_output_extra_infos(None, None, 2) is None
    with pytest.raises(ValueError, match="duplicate output_extra_info"):
        merge_output_extra_infos([{"a": 1}], [{"b": 2}], 1)
    with pytest.raises(ValueError, match="align"):
        merge_output_extra_infos(None, [{"a": 1}], 2)


def test_dp_group_routing_handles_input_embeds_only_requests(monkeypatch):
    from sglang.srt.managers.data_parallel_controller import (
        DPBudget,
        DataParallelController,
        LoadBalanceMethod,
    )

    sent = []
    monkeypatch.setattr(
        "sglang.srt.managers.data_parallel_controller.sock_send",
        lambda sock, req: sent.append((sock, req)),
    )
    controller = DataParallelController.__new__(DataParallelController)
    controller.workers = ["sock0", "sock1"]
    controller._active_workers = [0, 1]
    controller.load_balance_method = LoadBalanceMethod.TOTAL_TOKENS
    controller.dp_budget = DPBudget(2)

    req1 = SimpleNamespace(
        rid="r1",
        routed_dp_rank=1,
        input_ids=None,
        input_embeds=[[0.0, 1.0]] * 7,
        native_input_extra_infos={"group_name": "cfg", "group_size": 2, "group_scope": "s1"},
        input_extra_infos=None,
        session_id=None,
        session_params=None,
        omni_admission_error=None,
    )
    req2 = SimpleNamespace(
        rid="r2",
        routed_dp_rank=None,
        input_ids=None,
        input_embeds=[[0.0, 1.0]] * 5,
        native_input_extra_infos={"group_name": "cfg", "group_size": 2, "group_scope": "s1"},
        input_extra_infos=None,
        session_id=None,
        session_params=None,
        omni_admission_error=None,
    )
    assert controller.maybe_external_dp_rank_routing(req1) is True
    assert controller.maybe_external_dp_rank_routing(req2) is True
    assert [sock for sock, _ in sent] == ["sock1", "sock1"]
    assert controller.dp_budget.total_requests[1] == 1
    assert controller.dp_budget.total_tokens[1] == 5


def test_rust_server_batch_header_trailing_defaults_align_with_base_columns():
    from sglang.srt.rust_server.server import (
        _BATCH_HEADER_TRAILING_DEFAULTS,
        _EXTRAS_HEADER_COLS,
    )

    # 6 core columns + 12 extras columns + 10 trailing defaults == 28 base columns
    # preceding native_output_extra_infos / native_customized_info in Rust BatchHeader.
    assert 6 + _EXTRAS_HEADER_COLS + len(_BATCH_HEADER_TRAILING_DEFAULTS) == 28


def test_qsa_pad_write_loc_and_pad_page_use_physical_coordinates():
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
        QwenSparseAttnBackend,
    )

    backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
    backend.runner = SimpleNamespace(
        external_padding_token=256,
        external_padding_physical_token=128,
    )
    backend.req_to_token_pool = SimpleNamespace(
        external_padding_token=256,
        external_padding_physical_token=128,
    )
    backend.token_to_kv_pool = SimpleNamespace(
        qsa_compress_ratio=4,
        qsa_compressed_page_size=16,
        _external_pad_write_loc=32,
    )
    pad_write_loc = backend._qsa_pad_write_loc()
    assert pad_write_loc == 32
    assert pad_write_loc // backend.token_to_kv_pool.qsa_compressed_page_size == 2


def test_device_generic_helpers_and_ple_cpu_fallback(monkeypatch):
    from sglang.srt.integration.kv_capacity import _device
    from sglang.srt.integration.runtime_hooks import (
        SchedulerRuntimeHooks,
        effective_stream_interval,
    )
    from sglang.srt.managers.tp_worker import _current_device_stream_ptr
    from sglang.srt.models.qwen4_exp_ple_table import allocate_ple_host_table
    from sglang.srt.utils import video_decoder

    # _device preserves indexed form for any non-CPU accelerator device.
    assert _device(SimpleNamespace(device="cuda", gpu_id=2)) == "cuda:2"
    assert _device(SimpleNamespace(device="xpu", gpu_id=3)) == "xpu:3"
    assert _device(SimpleNamespace(device="xpu:1", gpu_id=3)) == "xpu:1"
    assert _device(SimpleNamespace(device="cpu", gpu_id=0)) == "cpu"

    # _current_device_stream_ptr works via torch.get_device_module without CUDA hardcoding.
    assert _current_device_stream_ptr(torch.device("cpu")) is None
    fake_mod = SimpleNamespace(
        current_stream=lambda dev: SimpleNamespace(
            **{f"{dev.type}_stream": 4242}
        )
    )
    monkeypatch.setattr(torch, "get_device_module", lambda dev: fake_mod)
    assert _current_device_stream_ptr(SimpleNamespace(type="xpu")) == 4242
    assert _current_device_stream_ptr(SimpleNamespace(type="cuda")) == 4242

    # PLE pinned fallback respects is_pin_memory_available() on CPU-only environments.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("sglang.srt.utils.is_pin_memory_available", lambda *a, **kw: False)
    table = allocate_ple_host_table((4, 8), torch.bfloat16, backend="pinned")
    assert table.shape == (4, 8)
    assert table.device.type == "cpu"

    # _pin_frame_tensor skips pinning when platform reports pin memory unavailable.
    cpu_frame = torch.zeros((2, 2))
    assert video_decoder._pin_frame_tensor(cpu_frame) is cpu_frame

    # RuntimeHooks accepts generic SGLANG_* env names without per-step env lookup.
    monkeypatch.setenv("SGLANG_FLUSH_PREFILL_BEFORE_DECODE", "1")
    monkeypatch.delenv("OMNI_FLOW_SGLANG_FLUSH_PREFILL_BEFORE_DECODE", raising=False)
    fake_sched = SimpleNamespace(result_queue=[(SimpleNamespace(is_extend=True), None)])
    hooks = SchedulerRuntimeHooks(fake_sched)
    assert hooks.should_disable_overlap_for_batch(lambda b: b.is_extend) is True
    monkeypatch.setenv("SGLANG_STREAM_RAMP_INTERVALS", "1,3")
    monkeypatch.delenv("OMNI_FLOW_STREAM_RAMP_INTERVALS", raising=False)
    assert effective_stream_interval(8, 0) == 1
    assert effective_stream_interval(8, 1) == 3
    assert effective_stream_interval(8, 4) == 8
