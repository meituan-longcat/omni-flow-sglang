"""Atomic request-group admission over the upstream prefill budget."""
import copy
from contextlib import ExitStack

from sglang.srt.integration.request_groups import admission_units
from sglang.srt.integration.prefill_ranges import InvalidPrefillRange


def abort_queued_group(scheduler, members, message, status_code=400):
    from concurrent.futures import Future
    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.managers.req_types import FINISH_ABORT
    from sglang.srt.managers.scheduler_components.request_list import ReqList
    from sglang.srt.mem_cache.common import release_kv_cache

    identities = {id(req) for req in members}
    if isinstance(scheduler.waiting_queue, ReqList):
        scheduler.waiting_queue._leave(members)
    else:
        scheduler.waiting_queue = [
            req for req in scheduler.waiting_queue if id(req) not in identities
        ]
    if isinstance(scheduler.grammar_manager.grammar_queue, ReqList):
        scheduler.grammar_manager.grammar_queue._leave(members)
    else:
        scheduler.grammar_manager.grammar_queue = [
            req for req in scheduler.grammar_manager.grammar_queue if id(req) not in identities
        ]
    for req in members:
        if isinstance(req.grammar, Future):
            req.grammar.cancel()
        retirer = getattr(scheduler, "request_retirer", None)
        if retirer is not None:
            if scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
                release_sender = getattr(scheduler, "release_prefill_sender", None)
                if callable(release_sender):
                    release_sender(req, abort_sender=True)
            retirer.abort(
                req,
                reason=FINISH_ABORT(message, status_code),
                finished_reason={
                    "type": "abort",
                    "status_code": status_code,
                    "message": message,
                },
            )
        else:
            scheduler._release_aborted_request(req)
            scheduler.beam_coordinator.retire_group(req)
            if scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
                scheduler.release_aborted_prefill_waiting_req(req)
            elif req.kv.holds_kv or req.kv.holds_mamba:
                release_kv_cache(req, scheduler.tree_cache, checkpoint=False)
            scheduler._reject_prepared_request(req, message, status_code)


def retract_group_unit(
    batch,
    unit,
    remaining_count: int,
    *,
    backup_backend: str,
    request_retirer=None,
):
    """Release every member of a multi-request unit and decide requeue vs abort."""
    from http import HTTPStatus
    from sglang.srt.managers.schedule_batch import FINISH_ABORT
    from sglang.srt.mem_cache.common import discard_kv_cache_backup

    if request_retirer is not None:
        saved = [batch.release_req(i, remaining_count, request_retirer) for i in unit]
    else:
        saved = [batch.release_req(i, remaining_count) for i in unit]
    if all(saved):
        return [batch.reqs[i] for i in unit], []
    aborted = []
    for i in unit:
        member = batch.reqs[i]
        if backup_backend != "none":
            discard_kv_cache_backup(member, batch.tree_cache, backup_backend)
        member.to_finish = FINISH_ABORT(
            "Request group retraction could not preserve every member's KV backup.",
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
        )
        aborted.append(member)
    return [], aborted


def select_preemptible_units(
    req,
    sorted_valid_running_reqs,
    *,
    priority_sign: int,
    threshold: int,
    min_tokens_to_remove: int,
    token_offset_fn,
):
    """Select complete atomic units whose members all satisfy priority preemption."""
    selected_ids = set()
    preemptible_reqs = []
    remaining = min_tokens_to_remove
    for running_req in sorted_valid_running_reqs:
        if id(running_req) in selected_ids:
            continue
        key = running_req.get_group_specs()[0]
        unit = (
            [running_req]
            if key is None
            else [
                candidate
                for candidate in sorted_valid_running_reqs
                if candidate.get_group_specs()[0] == key
            ]
        )
        if not all(
            (req.priority - member.priority) * (-priority_sign) > threshold
            for member in unit
        ):
            continue
        for member in unit:
            selected_ids.add(id(member))
            preemptible_reqs.append(member)
            remaining -= token_offset_fn(member)
        if remaining <= 0:
            break
    return preemptible_reqs, remaining


def partition_preempted_units(preemptible_reqs, backups, *, tree_cache, backup_backend: str):
    """Partition preempted members into requeuable vs aborted complete units."""
    from http import HTTPStatus
    from sglang.srt.managers.schedule_batch import FINISH_ABORT
    from sglang.srt.mem_cache.common import discard_kv_cache_backup

    failed_keys = {
        member.get_group_specs()[0]
        for member, saved in backups.items()
        if not saved and member.get_group_specs()[0] is not None
    }
    requeue, abort = [], []
    for member in preemptible_reqs:
        if not backups[member] or member.get_group_specs()[0] in failed_keys:
            if backup_backend != "none":
                discard_kv_cache_backup(member, tree_cache, backup_backend)
            member.to_finish = FINISH_ABORT(
                "Priority preemption could not preserve every admission unit member's KV backup.",
                status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            )
            abort.append(member)
        else:
            requeue.append(member)
    return requeue, abort


def waiting_units(scheduler):
    units, invalid = admission_units(scheduler.waiting_queue)
    for key, message in invalid.items():
        abort_queued_group(scheduler,
            [req for req in scheduler.waiting_queue if req.get_group_specs()[0] == key], message)
    return units


def _reserve_group(adder, members, alignment):
    """Trial only budget counters; hold prefix locks throughout trial and commit."""
    from sglang.srt.managers.schedule_policy import AddReqResult, beam_decode_budget

    probe = copy.copy(adder)
    probe.memory_budget = copy.copy(adder.memory_budget)
    probe.can_run_list = list(adder.can_run_list)
    if adder.prefill_max_requests is not None and len(probe.can_run_list) + len(members) > adder.prefill_max_requests:
        return False
    for req in members:
        total_tokens, state_slots = probe._prefill_charge(req)
        if not probe.memory_budget.state_slots_fit(state_slots):
            return False
        admission = probe._select_prefill_admission(
            req, total_tokens=total_tokens, state_slots=state_slots,
            host_hit_length=0, window_host_hit_lengths=req.window_host_hit_lengths,
            truncation_align_size=alignment, has_chunked_req=False,
        )
        if isinstance(admission, AddReqResult) or admission.is_chunked:
            return False
        if not probe._kv_shard_reserve_scratch(admission.prefix_len, admission.extend_len):
            return False
        probe._update_prefill_budget(
            admission.prefix_len, admission.extend_len,
            beam_decode_budget(req, admission.max_new_tokens), req.retracted_stain,
            state_slots=state_slots,
            request_rows=probe._request_rows_for_req(req),
            request_slot_reserve=probe._request_slot_reserve_for_req(
                req, extend_input_len=admission.extend_len
            ),
            replay_len=admission.replay_len,
            admitted_chunk_limit=(
                admission.chunk_limit if probe.exact_chunk_fill else None
            ),
        )
        probe.can_run_list.append(req)
    return True


def admit_group(scheduler, adder, members, running_batch, running_loras):
    """Return False to defer the complete unit; never commit a partial group."""
    from sglang.srt.managers.schedule_policy import AddReqResult, beam_decode_budget

    if scheduler.dllm_config is not None or any(req.beam_group is not None for req in members):
        abort_queued_group(scheduler, members, "CFG groups cannot share dLLM/beam scheduling")
        return True
    if len(adder.can_run_list) + len(members) > scheduler.get_num_allocatable_reqs(
        len(running_batch.reqs), running_batch=running_batch
    ):
        return False
    modes = {req.token_indices_to_pool is not None for req in [*adder.can_run_list, *members]}
    if len(modes) > 1:
        return False
    if scheduler.enable_lora:
        trial_loras = set(running_loras)
        for req in members:
            if not scheduler.can_schedule_lora_req(req, trial_loras):
                return False
            trial_loras.add(req.lora_id)
    if scheduler.enable_hicache_storage or scheduler.enable_lmcache:
        if not all(scheduler.tree_cache.check_prefetch_progress(req.cache_request_handle) for req in members):
            return False
    try:
        for req in members:
            if scheduler.enable_hicache_storage or scheduler.enable_lmcache:
                loaded, start = scheduler.tree_cache.pop_prefetch_loaded_span(req.cache_request_handle)
                if loaded > 0:
                    req.storage_hit_length, req.storage_hit_start = loaded, start
                    req.host_hit_is_storage = False
            req.init_next_round_input(scheduler.tree_cache)
            if scheduler.enable_hicache_storage:
                if scheduler._prefetch_after_device_hit_loss(req):
                    return False
                pipeline = scheduler.tree_cache.buffer_pipeline
                if pipeline is not None and not pipeline.prepare_staged_prefetch(req):
                    return False
        tokens = sum(adder.ceil_paged_tokens(len(req.full_untruncated_fill_ids) - req.prefix_len) for req in members)
        if tokens > scheduler.max_prefill_tokens or (scheduler.chunked_prefill_size is not None and tokens > scheduler.chunked_prefill_size):
            abort_queued_group(scheduler, members, "request group exceeds atomic prefill capacity")
            return True
        with ExitStack() as locks:
            for req in members:
                locks.enter_context(adder._lock_node(req.last_node))
            if not _reserve_group(adder, members, scheduler.truncation_align_size):
                return False
            delayer = adder.prefill_delayer_single_pass
            if delayer is not None and not delayer.negotiate_should_allow_prefill(
                local_prefillable=True, running_batch=running_batch.batch_size(),
                max_prefill_bs=adder.max_prefill_bs, max_running_requests=adder.max_running_requests,
                waiting_queue_len=adder.waiting_queue_len,
            ):
                return False
            # Stage all fallible host-load/scratch work on a budget copy before
            # any member joins can_run_list. A deferred sibling cannot leave a
            # partial group committed to this forward.
            probe = copy.copy(adder)
            probe.memory_budget = copy.copy(adder.memory_budget)
            probe.can_run_list = list(adder.can_run_list)
            probe.prefill_delayer_single_pass = None
            prepared = []
            for req in members:
                selection = probe.add_one_req(
                    req, has_chunked_req=scheduler.chunked_req is not None,
                    truncation_align_size=scheduler.truncation_align_size,
                    atomic_group=True, prepare_only=True,
                )
                if isinstance(selection, AddReqResult):
                    return False
                admission, gap = selection
                if admission.is_chunked:
                    return False
                locks.enter_context(adder._lock_node(req.last_node))
                probe._update_prefill_budget(
                    admission.prefix_len, admission.extend_len,
                    beam_decode_budget(req, admission.max_new_tokens),
                    req.retracted_stain,
                    state_slots=gap,
                    request_rows=probe._request_rows_for_req(req),
                    request_slot_reserve=probe._request_slot_reserve_for_req(
                        req, extend_input_len=admission.extend_len
                    ),
                    replay_len=admission.replay_len,
                    admitted_chunk_limit=(
                        admission.chunk_limit if probe.exact_chunk_fill else None
                    ),
                )
                probe.can_run_list.append(req)
                prepared.append((req, admission, gap))
            adder.kv_shard_block_bound_pages = probe.kv_shard_block_bound_pages
            adder.kv_shard_chunk_pages = probe.kv_shard_chunk_pages
            for req, admission, gap in prepared:
                adder._commit_prefill_admission(req, admission, gap)
        if scheduler.enable_lora:
            running_loras.update(req.lora_id for req in members)
        return True
    except InvalidPrefillRange as exc:
        abort_queued_group(scheduler, members, str(exc))
        return True
    finally:
        for req in members:
            if req not in adder.can_run_list:
                req.kv.mamba_cow_src_index = None
                req.kv.mamba_needs_clear = False
                if req.kv.holds_mamba and req.session is None:
                    state_slots = getattr(
                        getattr(scheduler, "token_to_kv_pool_allocator", None),
                        "state_slots",
                        None,
                    )
                    if state_slots is None:
                        state_slots = scheduler.tree_cache.req_to_token_pool.mamba_allocator
                    state_slots.free(req.kv.mamba_pool_idx.unsqueeze(-1))
                    req.kv.mamba_pool_idx = None
