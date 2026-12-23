"""Startup and forward hooks for external request resources.

The selected adapter translates engine objects. Resource registration and all
request-time IO remain owned by the adapter's native resource runtime.
"""
from sglang.srt.integration.request_bridge import (
    create_request_bridge,
    validate_request_bridge_args,
)


def initialize_runner_cache(runner):
    args = runner.server_args
    validate_request_bridge_args(args)
    runner.request_cache = None
    if not (args.enable_request_cache or args.enable_omni_kv_cache):
        return
    from sglang.srt.mem_cache.request_cache import RequestCache

    if RequestCache is None:
        raise RuntimeError("external request resources require a configured RequestCache")
    # Draft runners must not silently rebind the target singleton's model and
    # graph buffers. Typed speculative input semantics have not been ported.
    if runner.is_draft_worker:
        target = RequestCache.get_instance()
        factory = getattr(target, 'create_auxiliary_view', None)
        if factory is None:
            raise ValueError('selected resource adapter has no auxiliary runner contract')
        runner.request_cache = factory(runner)
        return
    cache = RequestCache.get_instance(
        args, gpu_id=runner.gpu_id, run_device=runner.device, create=False
    )
    bind_runner_cache(runner, cache)


def bind_runner_cache(runner, cache):
    """Bind an explicitly supplied view; candidate revisions never use singleton lookup."""
    bound_runner = getattr(cache, "model_runner", None)
    if bound_runner is not None and bound_runner is not runner:
        raise ValueError("request-cache view is already bound to another model runner")
    cache.init_buffer(runner.model_config, runner.model, runner)
    runner.request_cache = cache


def initialize_scheduler_bridge(scheduler):
    """Startup transaction: failed numerical binding closes its original owners.

    A failed close remains a failure with both causes retained. It never
    authorizes force-release of a retained native call or an unknown IO fence.
    """
    try:
        _initialize_scheduler_bridge(scheduler)
    except BaseException as startup_error:
        try:
            bridge = getattr(scheduler, "request_bridge", None)
            rpc = getattr(scheduler, "rpc_bridge", None)
            if bridge is not None:
                bridge.close()
            if rpc is not None and rpc is not getattr(bridge, "rpc", None):
                rpc.close()
        except BaseException as cleanup_error:
            raise BaseExceptionGroup("scheduler startup and original-owner cleanup failed",
                                     [startup_error, cleanup_error]) from None
        raise


def _initialize_scheduler_bridge(scheduler):
    cache = scheduler.tp_worker.model_runner.request_cache
    scheduler.request_bridge = None
    scheduler.rpc_bridge = None
    if cache is not None:
        registrar = getattr(type(cache), "register_scheduler_endpoints", None)
        if registrar is not None:
            registrar(scheduler)
        scheduler.request_bridge = create_request_bridge(scheduler, type(cache))
        binder = getattr(cache, "bind_numerical_driver", None)
        if binder is None:
            raise TypeError("request adapter requires an explicit numerical driver binding")
        binder(scheduler.tp_worker.model_runner, scheduler.request_bridge)
        bundle_worker = next(
            (
                worker
                for worker in (
                    getattr(scheduler, "model_worker", None),
                    getattr(scheduler, "draft_worker", None),
                    scheduler.tp_worker,
                )
                if worker is not None and hasattr(worker, "target_worker")
            ),
            None,
        )
        if bundle_worker is not None:
            bundle_binder = getattr(cache, "bind_numerical_bundle", None)
            if bundle_binder is None:
                raise TypeError("request adapter requires an explicit numerical bundle binding")
            bundle_binder(bundle_worker)
    adapter = getattr(scheduler, "_async_rpc_adapter", None)
    if adapter is not None:
        from sglang.srt.runtime_context import get_parallel
        parallel = get_parallel()
        if getattr(scheduler, "frontend_rpc_group", None) is None:
            group = scheduler.tp_group
            expected = list(range(parallel.pp_rank * parallel.tp_size,
                                  (parallel.pp_rank + 1) * parallel.tp_size))
            if (list(group.ranks) != expected or group.world_size != parallel.tp_size
                    or group.rank_in_group != parallel.tp_rank):
                raise ValueError("stage RPC requires the actual complete stage TP group")
        # External resource callbacks and management callbacks must share the
        # same native loop/CompletionPort owner when both adapters are bound.
        bridge = scheduler.request_bridge
        if bridge is not None:
            scheduler.rpc_bridge = getattr(bridge, "rpc", None)
            if scheduler.rpc_bridge is None:
                raise TypeError("request bridge must expose its original RPC owner")
        else:
            scheduler.rpc_bridge = adapter.create_scheduler_rpc(scheduler)


def close_scheduler_bridges(scheduler):
    """Graceful teardown joins the original stage owner before model resources."""
    bridge = getattr(scheduler, "request_bridge", None)
    rpc = getattr(scheduler, "rpc_bridge", None)
    if rpc is not None:
        while rpc:
            rpc.poll()
            if rpc:
                rpc.loop.wait_for_progress(timeout_ms=1)
    if bridge is not None:
        # Resource preparation may still require model execution. Its owner
        # explicitly refuses an incomplete drain; never discard those handles.
        bridge.close()
    if rpc is not None and rpc is not getattr(bridge, "rpc", None):
        rpc.close()


def bind_request_feedback_relay(cache, future_map):
    """Bind optional generation feedback to the scheduler's native relay.

    FutureMap is initialized for non-overlap and direct
    forward workers. Resource-only adapters use explicit forward inputs and
    have no sampled-token feedback relay. Adapters providing the hook still
    receive the exact native map; a broken hook must fail startup.
    """
    bind = getattr(cache, "init_request_cache_overlap", None)
    if bind is not None:
        bind(future_map)


def poll_request_bridge(scheduler):
    bridge = scheduler.request_bridge
    if bridge is not None:
        bridge.poll()
    rpc = getattr(scheduler, "rpc_bridge", None)
    if rpc is not None and rpc is not getattr(bridge, "rpc", None):
        rpc.poll()


def request_bridge_pending(scheduler):
    bridge = scheduler.request_bridge
    return (bridge is not None and bridge.pending) or bool(getattr(scheduler, "rpc_bridge", None))


def wait_request_bridge(scheduler):
    bridge = scheduler.request_bridge
    if bridge is not None and bridge.pending:
        bridge.wait_for_progress()
    else:
        rpc = getattr(scheduler, "rpc_bridge", None)
        if rpc:
            rpc.loop.wait_for_progress(timeout_ms=1)


def failed_numerical_rows(result):
    """Return the immutable failed-row set for a consumed native batch result."""
    consumption = getattr(result, "_omni_numerical_consumption", None)
    if consumption is None or not consumption.failed_rows:
        return ()
    return frozenset(consumption.failed_rows)


def bind_numerical_result(scheduler, batch, result):
    """Bind a forward result handle through the active external resource adapter."""
    if getattr(scheduler, "request_bridge", None) is None:
        return
    cache = getattr(scheduler.tp_worker.model_runner, "request_cache", None)
    binder = getattr(cache, "bind_numerical_result", None) if cache is not None else None
    if binder is None:
        raise TypeError("request adapter requires an explicit bind_numerical_result binding")
    binder(batch, result)


def consume_request_result(scheduler, batch, result):
    """Engine D2H consumption only; native sample owns resource completion.

    The original scheduler's copy event still protects CPU token consumption.
    Custom output writes and failures have already entered the same native
    invocation; this boundary must never replay them as overlap writeback.
    """
    invocation = getattr(result, "_omni_numerical_invocation", None)
    if getattr(scheduler, "request_bridge", None) is not None or invocation is not None:
        cache = getattr(getattr(getattr(scheduler, "tp_worker", None), "model_runner", None), "request_cache", None)
        validator = getattr(cache, "validate_numerical_result", None) if cache is not None else None
        if validator is not None:
            validator(batch, result)
        elif invocation is not None and hasattr(type(invocation), "validate_result"):
            type(invocation).validate_result(batch, result)
        elif invocation is None:
            batch_invocation = getattr(batch, "_omni_numerical_invocation", None)
            if batch_invocation is not None and hasattr(type(batch_invocation), "validate_result"):
                type(batch_invocation).validate_result(batch, result)
            elif any(hasattr(req, "native_prepared_request") for req in getattr(batch, "reqs", ())):
                raise ValueError("native numerical result is missing its original invocation")
    copy_done = getattr(result, "copy_done", None)
    if copy_done is not None:
        copy_done.synchronize()
    if invocation is not None:
        # Immutable outcome of this exact native invocation, not a request-cache
        # event or a resource-release flag. Whole-cohort identity/order is checked
        # natively before projecting any numerical failure reason.
        result._omni_numerical_consumption = invocation.consume_input_outcome(batch.reqs, batch.forward_iter)
        commit_deferred = getattr(invocation, "commit_deferred_sample", None)
        if commit_deferred is not None:
            commit_deferred(
                getattr(result, "next_token_ids", None),
                getattr(result, "output_tensor_dict", None),
            )


def request_forward_lifecycle(forward):
    """Fence optional native writes around the complete synchronous forward.

    Does not wait on MM IO. The adapter records real stream completion and
    submits publication; terminal observation remains with the native owner.
    """
    from functools import wraps
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

    @wraps(forward)
    def wrapped(runner, forward_batch, *args, **kwargs):
        required_mask = (getattr(forward_batch, "request_cache_input", None) or {}).get("custom_mask_required", False)
        if required_mask and not getattr(runner.attn_backend, "supports_external_extend_mask", False):
            raise RuntimeError("selected attention backend cannot apply the required external extend mask")
        cache = runner.request_cache
        if cache is None or forward_batch.forward_mode.is_idle():
            return forward(runner, forward_batch, *args, **kwargs)
        if get_is_capture_mode():
            return forward(runner, forward_batch, *args, **kwargs)
        # Fixed native continuation. This wrapper only crosses the numerical
        # engine boundary; it owns no preparation, publication or error state.
        return cache._native_numerical_driver.forward(forward_batch, args, kwargs)

    # Explicit startup contract, verified against the actually bound method.
    # Unrelated overrides are never silently unwrapped or routed as native.
    wrapped.__omni_numerical_forward__ = (wrapped, forward)
    return wrapped


def numerical_implementation(runner):
    """Resolve the explicitly wrapped actual method, never a model identity."""
    import types
    actual = runner.forward
    function = getattr(actual, "__func__", None)
    binding = getattr(function, "__omni_numerical_forward__", None)
    if (not isinstance(binding, tuple) or len(binding) != 2
            or binding[0] is not function
            or getattr(actual, "__self__", None) is not runner):
        raise TypeError("actual runner.forward requires an explicit numerical implementation binding")
    return types.MethodType(binding[1], runner)


def capture_graph_inputs(graph_runner, forward_batch):
    cache = graph_runner.model_runner.request_cache
    capture = getattr(cache, 'cuda_graph_capture_one_batch', None)
    # An adapter may own KV/state without declaring external tensor inputs.
    # Native token IDs (including multi-token verify rows) are already staged
    # by the graph runner and do not use the typed-input bridge.
    if capture is None or getattr(cache, 'input_tensor_specs', None) == ():
        return
    if graph_runner.captured_req_width != 1:
        raise ValueError('external request graph inputs require one token per request')
    capture(forward_batch, [1] * forward_batch.batch_size)


def replay_graph_inputs(graph_runner, forward_batch):
    cache = graph_runner.model_runner.request_cache
    replay = getattr(cache, 'cuda_graph_replay', None)
    if replay is None or getattr(cache, 'input_tensor_specs', None) == ():
        return
    replay(forward_batch, graph_runner.bs, graph_runner.raw_bs,
           [length - 1 for length in forward_batch.seq_lens_cpu.tolist()],
           [1] * graph_runner.raw_bs,
           forward_batch.reqs,
           enable_overlap=not graph_runner.model_runner.server_args.disable_overlap_schedule)


def capture_prefill_graph_inputs(graph_runner, forward_batch):
    cache = getattr(graph_runner.model_runner, "request_cache", None)
    capture = getattr(cache, "cuda_graph_capture_prefill", None)
    if capture is not None:
        capture(forward_batch)


def replay_prefill_graph_inputs(
    graph_runner, forward_batch, static_forward_batch, raw_num_tokens, capture_num_tokens
):
    cache = getattr(graph_runner.model_runner, "request_cache", None)
    replay = getattr(cache, "cuda_graph_replay_prefill", None)
    if replay is not None:
        replay(
            forward_batch,
            static_forward_batch,
            raw_num_tokens=raw_num_tokens,
            capture_num_tokens=capture_num_tokens,
        )


def resolve_inputs(batch, future_map, request_cache):
    from sglang.srt.managers.overlap_utils import resolve_forward_inputs

    if request_cache is not None:
        if (not batch.spec_algorithm.is_none() and request_cache.input_tensor_specs
                and getattr(request_cache, 'speculative_feedback_contract', None) is None):
            raise RuntimeError("request-cache speculative feedback contract is not installed")
        # Native resolution consumes mixed prefill staging and may poison its
        # token relay in debug builds. Capture/gather custom inputs first.
        request_cache.prepare_request_cache_inputs(batch)
        request_cache.resolve_request_cache_futures(batch)
    return resolve_forward_inputs(batch, future_map)


def store_feedback(request_cache, indices, result):
    if request_cache is not None:
        request_cache.store_request_cache_futures(indices, result)


def sample_generation(runner, logits_output, forward_batch):
    cache = getattr(runner, "request_cache", None)
    if cache is None:
        sample = getattr(runner.model, "sample", None)
        if sample is None:
            return runner.sample(logits_output, forward_batch), None
        return sample(forward_batch, runner.sample, logits_output)
    invocation = getattr(forward_batch, "_omni_numerical_invocation", None)
    sampler = getattr(runner, "_omni_numerical_sampler", None)
    if invocation is None or sampler is None:
        raise RuntimeError("native request sampling requires its original numerical invocation")
    return sampler.run(invocation, logits_output, forward_batch)


def external_generation_bundle(function):
    """Explicit startup binding of an unwrapped SG numerical/scheduler stage."""
    from functools import wraps

    @wraps(function)
    def wrapped(worker, batch, *args, **kwargs):
        if worker.target_worker.model_runner.request_cache is None:
            return function(worker, batch, *args, **kwargs)
        return worker._omni_numerical_bundle.forward(batch, args, kwargs)

    wrapped.__omni_numerical_bundle__ = (wrapped, function)
    return wrapped


def accept_request_checkpoints(scheduler, batch):
    """Notify the adapter only after native EOS/stop acceptance has completed."""
    cache = scheduler.tp_worker.model_runner.request_cache
    notify = getattr(cache, "checkpoint_accepted", None) if cache is not None else None
    if notify is not None:
        for req in batch.reqs:
            notify(req)
