"""Cohesive direct ``ForwardMode.DECODE`` admission for single-token cached-prefix requests.

When every request admitted in a scheduling pass has a materialized KV prefix
and exactly one uncomputed token (for example, a disaggregated decode handoff
or a warm cache hit ending one token before generation), executing that token
directly through the decode CUDA graph avoids an eager prefill forward and
merges cleanly into an active decode batch without preempting running requests.
"""

from __future__ import annotations

from typing import Any, List, Optional

import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.layers.cp.base import is_cp_sharded_padded
from sglang.srt.managers.overlap_utils import RelayPayload
from sglang.srt.managers.schedule_batch import (
    Req,
    ScheduleBatch,
    split_cached_prefix_by_tier,
)
from sglang.srt.managers.scheduler_components.request_list import move
from sglang.srt.mem_cache.allocation import (
    _prefix_kv_indices,
    alloc_req_slots,
    write_cache_indices,
)
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.observability.req_time_stats import set_time_batch
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.utils.device import async_h2d, is_pin_memory_available


def can_admit_direct_decode(
    scheduler: Any,
    can_run_list: List[Req],
    running_batch: ScheduleBatch,
) -> bool:
    """True iff every admitted request is a single uncomputed token past a
    materialized KV prefix and can safely execute inside ``ForwardMode.DECODE``.
    """
    if (
        not can_run_list
        or scheduler.dllm_config is not None
        or scheduler.disaggregation_mode == DisaggregationMode.PREFILL
        or not scheduler.spec_algorithm.is_none()
        or scheduler.chunked_req is not None
        or scheduler.model_config.is_encoder_decoder
        or scheduler.enable_lora
        or scheduler.enable_hierarchical_cache
        or scheduler.enable_unified_cache_external_linker
        or scheduler.enable_hisparse
        or get_parallel().pp_size > 1
        or get_parallel().dcp_enabled
        or is_cp_sharded_padded()
        or get_exec().deterministic.enable_deterministic_inference
        or get_exec().features.enable_encoder_swa_bounded_replay
        or get_exec().mamba.enable_mamba_extra_buffer
        or getattr(scheduler.tp_worker.model_runner, "prefill_aware_swa", False)
        or getattr(scheduler.tp_worker.model_runner, "decode_cuda_graph_runner", None)
        is None
    ):
        return False

    allocator = scheduler.token_to_kv_pool_allocator
    external_slots = getattr(allocator, "requires_request_slots", False)
    has_mamba_pool = (
        getattr(scheduler.req_to_token_pool, "mamba_pool", None) is not None
    )
    if has_mamba_pool and not external_slots:
        return False

    request_cache = getattr(scheduler.tp_worker.model_runner, "request_cache", None)
    if request_cache is not None and (
        getattr(request_cache, "feedback_keys", None)
        or getattr(request_cache, "input_keys", None)
    ):
        return False

    if not running_batch.is_empty():
        if (
            running_batch.is_prefill_only
            or running_batch.return_logprob
            or running_batch.has_grammar
            or running_batch.return_hidden_states
            or any(r.beam_group is not None for r in running_batch.reqs)
            or (
                running_batch.sampling_info is not None
                and running_batch.sampling_info.penalizer_orchestrator.is_required
            )
        ):
            return False

    page_size = max(1, int(getattr(scheduler, "page_size", 1) or 1))
    for req in can_run_list:
        if (
            req.prefix_len <= 0
            or req.extend_len != 1
            or req.extend_end != req.prefix_len + 1
            or req.extend_end != len(req.get_fill_ids())
            or req.kv.holds_kv
            or req.sampling_params.max_new_tokens <= 0
            or req.return_logprob
            or req.return_hidden_states
            or req.return_routed_experts
            or req.return_sampling_mask
            or req.input_embeds is not None
            or req.multimodal_inputs is not None
            or req.positional_embed_overrides is not None
            or req.grammar is not None
            or req.beam_group is not None
            or req.lora_id is not None
            or getattr(req, "mamba_branching_seqlen", None) is not None
            or getattr(req, "swa_branching_seqlen", None) is not None
        ):
            return False
        if not external_slots and page_size > 1 and (req.prefix_len % page_size != 0):
            return False
    return True


def alloc_prefix_for_direct_decode(
    batch: ScheduleBatch,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate request rows and materialize cached prefix indices ``[0, prefix_len)``
    without allocating the single new token slot yet (the immediately following
    ``prepare_for_decode`` -> ``alloc_for_decode`` maps position ``prefix_len``).
    """
    batch.maybe_evict_swa()
    prefix_tensors = [_prefix_kv_indices(batch, r) for r in batch.reqs]
    pin_memory = is_pin_memory_available(batch.device)
    prefix_lens_cpu = torch.tensor(
        [r.prefix_len for r in batch.reqs], dtype=torch.int64, pin_memory=pin_memory
    )
    prefix_lens_device = prefix_lens_cpu.to(batch.device, non_blocking=True)
    zero_extend_cpu = torch.zeros(
        len(batch.reqs), dtype=torch.int64, pin_memory=pin_memory
    )
    zero_extend_device = zero_extend_cpu.to(batch.device, non_blocking=True)
    empty_out = torch.empty((0,), dtype=torch.int64, device=batch.device)

    storage = kv_storage_of(batch.req_to_token_pool, batch.token_to_kv_pool_allocator)
    req_pool_indices = alloc_req_slots(
        storage,
        batch.token_to_kv_pool_allocator.state,
        batch.reqs,
        batch.tree_cache,
    )
    req_pool_indices_cpu = torch.tensor(
        req_pool_indices, dtype=torch.int64, pin_memory=pin_memory
    )
    req_pool_indices_device = req_pool_indices_cpu.to(batch.device, non_blocking=True)

    write_cache_indices(
        empty_out,
        req_pool_indices_device,
        req_pool_indices_cpu,
        prefix_lens_device,
        prefix_lens_cpu,
        prefix_lens_device,
        prefix_lens_cpu,
        zero_extend_device,
        zero_extend_cpu,
        prefix_tensors,
        batch.req_to_token_pool,
    )
    batch.req_to_token_pool.alloc_aux_to_lengths(
        req_pool_indices_cpu=req_pool_indices_cpu,
        target_seq_lens_cpu=prefix_lens_cpu,
    )
    for req, pre_len in zip(batch.reqs, prefix_lens_cpu.tolist()):
        req.kv.set_row_len(pre_len)
        batch.tree_cache.maybe_hand_to_session(req)
    return (
        req_pool_indices_device,
        req_pool_indices_cpu,
        prefix_lens_device,
        prefix_lens_cpu,
    )


def prepare_batch_for_direct_decode(
    batch: ScheduleBatch,
    sampling_info: SamplingBatchInfo,
) -> List[int]:
    """Populate ``batch`` as ``ForwardMode.DECODE`` ready for ``prepare_for_decode``."""
    batch.forward_mode = ForwardMode.DECODE
    reqs = batch.reqs
    (
        req_pool_indices_device,
        req_pool_indices_cpu,
        prefix_lens_device,
        prefix_lens_cpu,
    ) = alloc_prefix_for_direct_decode(batch)

    seed_tokens: List[int] = []
    orig_seq_lens: List[int] = []
    for req in reqs:
        pre_len = req.prefix_len
        fill_ids = req.get_fill_ids()
        seed_tokens.append(int(fill_ids[pre_len]))
        orig_seq_lens.append(max(pre_len, len(req.origin_input_ids) - 1))
        if not req.retracted_stain:
            new_cached = pre_len - req.already_computed
            req.cached_tokens += new_cached
            if not req._cache_breakdown_computed:
                (
                    req.cached_tokens_device,
                    req.cached_tokens_host,
                    req.cached_tokens_storage,
                ) = split_cached_prefix_by_tier(
                    prefix_len=pre_len,
                    host_hit_len=req.materialized_host_hit_len(),
                    storage_hit_len=req.storage_hit_length,
                    storage_hit_start=req.storage_hit_start,
                    host_hit_is_storage=req.host_hit_is_storage,
                )
                req._cache_breakdown_computed = True
            req.already_computed = req.extend_end
        req.is_retracted = False

    pin_memory = is_pin_memory_available(batch.device)
    batch.input_ids = None
    batch.prefill_input_ids_cpu = None
    batch.req_pool_indices = req_pool_indices_device
    batch.req_pool_indices_cpu = req_pool_indices_cpu
    batch.seq_lens = prefix_lens_device
    batch.seq_lens_cpu = prefix_lens_cpu
    batch.orig_seq_lens = torch.tensor(
        orig_seq_lens, dtype=torch.int32, pin_memory=pin_memory
    ).to(batch.device, non_blocking=True)
    batch.out_cache_loc = None
    batch.seq_lens_sum = None
    batch.input_embeds = None
    batch.replace_embeds = None
    batch.replace_positions = None
    batch.multimodal_inputs = [None] * len(reqs)
    batch.extend_lens = None
    batch.prefix_lens = None
    batch.extend_num_tokens = None
    batch.extend_logprob_start_lens = None
    batch.extend_input_logprob_token_ids = None
    batch.mamba_cow_src_indices = None
    batch.mamba_cow_dst_indices = None
    batch.mamba_clear_indices = None
    batch.sampling_info = sampling_info
    return seed_tokens


def try_admit_direct_decode_batch(
    scheduler: Any,
    can_run_list: List[Req],
    admitted: List[Req],
    running_batch: ScheduleBatch,
    adder: Any,
) -> Optional[ScheduleBatch]:
    """Try admitting ``can_run_list`` directly into ``running_batch`` as decode.

    Returns the updated ``running_batch`` on admission, or ``None`` to fall back
    to the standard extend/prefill batch path with zero side effects.
    """
    if not can_admit_direct_decode(scheduler, can_run_list, running_batch):
        return None
    new_batch = ScheduleBatch.init_new(
        can_run_list,
        scheduler.req_to_token_pool,
        scheduler.token_to_kv_pool_allocator,
        scheduler.tree_cache,
        scheduler.model_config,
        scheduler.enable_overlap,
        scheduler.spec_algorithm,
        chunked_req=None,
    )
    if new_batch.is_prefill_only:
        return None
    sampling_info = SamplingBatchInfo.from_schedule_batch(
        new_batch,
        scheduler.model_config.vocab_size,
    )
    if sampling_info.penalizer_orchestrator.is_required:
        return None
    seed_tokens = prepare_batch_for_direct_decode(new_batch, sampling_info)
    seed_gpu = async_h2d(seed_tokens, dtype=torch.int64, device=scheduler.device)
    scheduler.future_map.flush_deferred_relay()
    if scheduler.enable_overlap:
        scheduler.forward_stream.wait_stream(scheduler.schedule_stream)
        with scheduler.forward_stream_ctx:
            scheduler.future_map.stash(
                new_batch.req_pool_indices,
                RelayPayload(bonus_tokens=seed_gpu),
            )
        new_batch.req_pool_indices.record_stream(scheduler.forward_stream)
        seed_gpu.record_stream(scheduler.forward_stream)
    else:
        scheduler.future_map.stash(
            new_batch.req_pool_indices,
            RelayPayload(bonus_tokens=seed_gpu),
        )
    move(admitted, scheduler.running_reqs)
    scheduler._maybe_log_schedule_decision(
        can_run_list=can_run_list, running_batch=running_batch, adder=adder
    )
    set_time_batch(can_run_list, "set_forward_entry_time")
    if running_batch.is_empty():
        return new_batch
    running_batch.merge_batch(new_batch)
    return running_batch
