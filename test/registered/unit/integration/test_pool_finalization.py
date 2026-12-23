"""Pool sealing belongs to the explicitly selected external adapter."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.srt.integration.external_pool import finalize_external_bundle


@pytest.mark.parametrize("cache", [None, SimpleNamespace(enable_omni_kv_cache=False)])
def test_disabled_resources_need_no_finalization_hook(cache):
    finalize_external_bundle(SimpleNamespace(request_cache=cache))


def test_selected_adapter_owns_finalization():
    cache = SimpleNamespace(enable_omni_kv_cache=True, finalize_model_pools=Mock())
    runner = SimpleNamespace(request_cache=cache)
    finalize_external_bundle(runner)
    cache.finalize_model_pools.assert_called_once_with(runner)


def test_missing_contract_fails_before_graph_construction():
    runner = SimpleNamespace(request_cache=SimpleNamespace(enable_omni_kv_cache=True))
    with pytest.raises(TypeError, match="finalize_model_pools"):
        finalize_external_bundle(runner)


def test_adapter_failure_is_not_hidden():
    error = RuntimeError("unconfirmed pool sealing")
    cache = SimpleNamespace(enable_omni_kv_cache=True,
                            finalize_model_pools=Mock(side_effect=error))
    with pytest.raises(RuntimeError) as caught:
        finalize_external_bundle(SimpleNamespace(request_cache=cache))
    assert caught.value is error


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("speculative,has_draft", [(None, False), ("EAGLE", False), ("EAGLE", True)])
@pytest.mark.parametrize("preallocated", [False, True])
def test_pool_sealing_once_after_all_declared_planes(monkeypatch, enabled, speculative, has_draft, preallocated):
    from sglang.srt.managers.scheduler import Scheduler, kv_cache_builder
    from sglang.srt.model_executor.model_runner import ModelRunner
    import sglang.srt.model_executor.model_runner as model_runner_mod

    monkeypatch.setattr(
        model_runner_mod,
        "get_exec",
        lambda: SimpleNamespace(moe=SimpleNamespace(enable_paged_experts=False)),
    )

    events = []
    cache = SimpleNamespace(enable_omni_kv_cache=enabled,
                            finalize_model_pools=lambda runner: events.append("seal"))
    args = SimpleNamespace(enable_omni_kv_cache=enabled, speculative_algorithm=speculative)
    result = SimpleNamespace(max_total_num_tokens=16, max_running_requests=2,
        req_to_token_pool=object(), token_to_kv_pool=object(),
        token_to_kv_pool_allocator=object(), memory_pool_config=object(), unified_memory_pool=None)
    runner = SimpleNamespace(server_args=args, request_cache=cache,
        init_kv_cache_configurator=Mock(),
        kv_cache_configurator=SimpleNamespace(configure=lambda **kw: result),
        pre_model_load_memory=0, is_hybrid_swa=False,
        _init_post_memory_pool_components=Mock(), account_preloaded_weights=Mock(),
        memory_pool_config=None, req_to_token_pool=None, token_to_kv_pool_allocator=None)
    def allocate(draft_parallel_layout=None):
        events.append("target")
        ModelRunner.alloc_memory_pool(runner)
    worker = SimpleNamespace(model_runner=runner, preloaded_weights_bytes=0,
        alloc_memory_pool=allocate,
        get_memory_pool=lambda: (runner.req_to_token_pool, runner.token_to_kv_pool_allocator))
    draft = SimpleNamespace(preloaded_weights_bytes=0,
        draft_parallel_layout=None,
        alloc_memory_pool=lambda **kw: events.append("draft"), init_hicache_draft_plan=Mock()) if has_draft else None
    scheduler = SimpleNamespace(server_args=args, tp_worker=worker, draft_worker=draft)
    scheduler.init_target_memory_pool = lambda: Scheduler.init_target_memory_pool(scheduler)
    monkeypatch.setattr(kv_cache_builder, "resolve_decode_retraction_backup", lambda **kw: None)
    if preallocated:
        allocate()
        assert events == ["target"] + (["seal"] if enabled and not speculative else [])
    Scheduler.init_memory_pools(scheduler)
    expected = ["target"]
    if enabled and not speculative:
        expected.append("seal")
    if has_draft:
        expected.append("draft")
    if enabled and speculative:
        expected.append("seal")
    assert events == expected
