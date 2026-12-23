"""Unified external runtime hook boundary for SGLang schedulers and controllers.

Consolidates request admission/lifecycle, atomic-group scheduling, prefill
chunk alignment, and overlap forward/sample hooks behind a single composable
object so core SGLang scheduler/controller modules stay thin and easy to rebase.
"""

from __future__ import annotations

import copy
from contextlib import ExitStack
from http import HTTPStatus
import os
import sys
import time
import weakref
from typing import Any, Callable, List, Optional, Tuple

import zmq

from sglang.srt.integration.group_scheduler import (
    abort_queued_group,
    admit_group,
    waiting_units,
)
from sglang.srt.integration.prefill_ranges import (
    InvalidPrefillRange,
    parse_atomic_ranges,
)
from sglang.srt.integration.request_groups import (
    expired_incomplete_groups,
    group_specs,
)
from sglang.srt.integration.request_runtime import (
    accept_request_checkpoints,
    bind_numerical_result,
    bind_request_feedback_relay,
    close_scheduler_bridges,
    consume_request_result,
    initialize_scheduler_bridge,
    poll_request_bridge,
    request_bridge_pending,
    resolve_inputs,
    store_feedback,
    wait_request_bridge,
)
from sglang.srt.integration.rpc import (
    dispatch_rpc,
    recv_rpc_request,
    resolve_async_rpc_adapter,
    send_rpc_response,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import broadcast_pyobj


_IO_STRUCT_TYPES: Optional[Tuple[type, type, type, type]] = None
_SAMPLING_HISTORY_IMPORTS: Optional[Tuple[Any, Any, Any]] = None
_MM_INPUT_TYPES: Optional[Tuple[type, type]] = None


def _io_struct_types() -> Tuple[type, type, type, type]:
    global _IO_STRUCT_TYPES
    if _IO_STRUCT_TYPES is None:
        from sglang.srt.managers.io_struct import (
            AbortReq,
            BatchTokenizedGenerateReqInput,
            RpcReqInput,
            TokenizedGenerateReqInput,
        )
        _IO_STRUCT_TYPES = (
            RpcReqInput,
            AbortReq,
            TokenizedGenerateReqInput,
            BatchTokenizedGenerateReqInput,
        )
    return _IO_STRUCT_TYPES


def _sampling_history_imports() -> Tuple[Any, Any, Any]:
    global _SAMPLING_HISTORY_IMPORTS
    if _SAMPLING_HISTORY_IMPORTS is None:
        import sglang.srt.disaggregation.utils as disagg_utils
        import sglang.srt.managers.schedule_batch as schedule_batch
        import sglang.srt.sampling.sampling_params as sampling_params
        _SAMPLING_HISTORY_IMPORTS = (disagg_utils, schedule_batch, sampling_params)
    disagg_utils, schedule_batch, sampling_params = _SAMPLING_HISTORY_IMPORTS
    return (
        disagg_utils.prepare_abort,
        schedule_batch.FINISH_ABORT,
        sampling_params.get_request_sampling_history_range,
    )


def _mm_input_types() -> Tuple[type, type]:
    global _MM_INPUT_TYPES
    if _MM_INPUT_TYPES is None:
        from sglang.srt.managers.req_types import MultimodalProcessorOutput
        from sglang.srt.managers.schedule_batch import MultimodalInputs
        _MM_INPUT_TYPES = (MultimodalInputs, MultimodalProcessorOutput)
    return _MM_INPUT_TYPES


class SchedulerRuntimeHooks:
    """Single facade coordinating optional external KV, tensor IO, and group hooks.

    When no external RequestCache or async RPC adapter is configured, every
    lifecycle and step hook is a zero-overhead pass-through that preserves
    vanilla SGLang behavior.
    """

    __slots__ = ("scheduler", "_excluded_decode_batch", "_flush_prefill_before_decode")

    def __init__(self, scheduler: Any) -> None:
        self.scheduler = scheduler
        self._excluded_decode_batch: Any = None
        self._flush_prefill_before_decode: bool = (
            os.environ.get("SGLANG_FLUSH_PREFILL_BEFORE_DECODE")
            or os.environ.get("OMNI_FLOW_SGLANG_FLUSH_PREFILL_BEFORE_DECODE", "0")
        ) == "1"

    @classmethod
    def for_scheduler(cls, scheduler: Any) -> "SchedulerRuntimeHooks":
        hooks = getattr(scheduler, "_ext", None)
        if hooks is None:
            hooks = cls(scheduler)
            try:
                setattr(scheduler, "_ext", hooks)
            except Exception:
                pass
        return hooks

    # ------------------------------------------------------------------
    # Startup & teardown
    # ------------------------------------------------------------------

    def resolve_ipc_rpc_params(self, port_args: Any, parallel: Any) -> Tuple[Any, Optional[bool], Optional[int]]:
        """Resolve (native_transport_factory, rpc_rank_zero, rpc_stage) for IPC setup."""
        scheduler = self.scheduler
        scheduler.frontend_rpc_group = None
        if getattr(port_args, "external_frontend_dp_ranks", None) is not None:
            from sglang.srt.distributed.parallel_state import init_frontend_rpc_group

            scheduler.frontend_rpc_group = init_frontend_rpc_group(
                parallel.tp_size, scheduler.server_args.nnodes
            )
        scheduler._async_rpc_adapter = resolve_async_rpc_adapter(scheduler.server_args)
        staged_rpc = scheduler._async_rpc_adapter is not None
        native_transport_factory = (
            scheduler._async_rpc_adapter.bind_transport_socket if staged_rpc else None
        )
        rpc_rank_zero = (
            scheduler.frontend_rpc_group.rank_in_group == 0
            if scheduler.frontend_rpc_group is not None
            else (False if staged_rpc else None)
        )
        rpc_stage = (
            parallel.pp_rank
            if staged_rpc
            and (
                scheduler.frontend_rpc_group.rank_in_group == 0
                if scheduler.frontend_rpc_group is not None
                else parallel.tp_rank == 0
            )
            else None
        )
        return native_transport_factory, rpc_rank_zero, rpc_stage

    def init_output_transport_and_bridge(self, port_args: Any = None) -> None:
        """Initialize embedded RustServer (if enabled) and external request bridge."""
        scheduler = self.scheduler
        if port_args is None:
            scheduler.maybe_init_rust_server()
        else:
            scheduler.maybe_init_rust_server(port_args)
        try:
            scheduler.init_external_request_bridge()
        except BaseException as primary:
            if scheduler.rust_server is not None:
                try:
                    scheduler.rust_server.server.shutdown()
                except BaseException as cleanup:
                    raise BaseExceptionGroup(
                        "generation binding and original RustServer cleanup failed",
                        [primary, cleanup],
                    )
            raise

    def init_bridge(self) -> None:
        initialize_scheduler_bridge(self.scheduler)

    def finalize_speculative_pools(self) -> None:
        scheduler = self.scheduler
        if scheduler.server_args.enable_omni_kv_cache and scheduler.server_args.speculative_algorithm:
            from sglang.srt.integration.external_pool import finalize_external_bundle

            finalize_external_bundle(scheduler.tp_worker.model_runner)

    def bind_feedback_relay(self, future_map: Any) -> None:
        request_cache = getattr(self.scheduler.tp_worker.model_runner, "request_cache", None)
        bind_request_feedback_relay(request_cache, future_map)

    def bind_receiver_rpc(self) -> Tuple[bool, Any, Any]:
        """Bind native RPC response sender & ingress for SchedulerRequestReceiver."""
        scheduler = self.scheduler
        adapter = getattr(scheduler, "_async_rpc_adapter", None)
        if adapter is not None:
            adapter.bind_response_sender(scheduler)
        return (
            adapter is not None,
            getattr(scheduler, "frontend_rpc_group", None),
            adapter.bind_ingress(scheduler) if adapter is not None else None,
        )

    def extra_dispatcher_entries(self) -> List[Tuple[type, Callable]]:
        adapter = getattr(self.scheduler, "_async_rpc_adapter", None)
        if adapter is not None:
            return [(adapter.native_request_type, self.scheduler.handle_rpc_request)]
        return []

    def serving_participants(self) -> list:
        bridge = self.scheduler.request_bridge
        return bridge.serving_participants() if bridge is not None else []

    def close(self) -> None:
        close_scheduler_bridges(self.scheduler)

    # ------------------------------------------------------------------
    # Intake, RPC & bridge progress
    # ------------------------------------------------------------------

    def filter_pp_relay_requests(self, recv_reqs: List[Any]) -> List[Any]:
        rpc_req_type = _io_struct_types()[0]
        adapter = getattr(self.scheduler, "_async_rpc_adapter", None)
        native_req_type = adapter.native_request_type if adapter is not None else None

        return [
            req
            for req in recv_reqs
            if not (
                (isinstance(req, rpc_req_type) and req.rpc_stage_local)
                or (native_req_type is not None and isinstance(req, native_req_type))
            )
        ]

    def begin_intake_batch(self) -> "_IntakeSegmentBuffer":
        return _IntakeSegmentBuffer(self.scheduler)

    def send_rpc_reply(self, recv_req: Any, output: Any) -> None:
        scheduler = self.scheduler
        if scheduler.ipc_channels.recv_from_rpc is None:
            return
        adapter = getattr(scheduler, "_async_rpc_adapter", None)
        if adapter is not None and isinstance(recv_req, adapter.native_request_type):
            recv_req.send_response(
                scheduler.ipc_channels.recv_from_rpc,
                output.success,
                output.message,
                output.stage_results,
            )
        else:
            send_rpc_response(scheduler.ipc_channels.recv_from_rpc, recv_req, output)

    def dispatch_rpc(self, recv_req: Any, pp_size: int) -> Any:
        return dispatch_rpc(self.scheduler, recv_req, pp_size=pp_size)

    def poll(self) -> None:
        poll_request_bridge(self.scheduler)

    def has_pending(self) -> bool:
        return request_bridge_pending(self.scheduler)

    def wait_if_pending(self) -> bool:
        if request_bridge_pending(self.scheduler):
            wait_request_bridge(self.scheduler)
            return True
        return False

    def input_transport_cleanup(self, recv_req: Any):
        native_cleanup = getattr(
            getattr(self.scheduler, "request_bridge", None),
            "input_transport_cleanup",
            None,
        )
        if native_cleanup is not None:
            return native_cleanup(recv_req)
        cleanup = ExitStack()
        if isinstance(recv_req.mm_inputs, _mm_input_types()):
            for item in recv_req.mm_inputs.mm_items:
                cleanup.callback(item.release_transport_proxies)
        return cleanup

    def validate_generation_admission(self, recv_req: Any) -> Optional[str]:
        """Validate external prefill ranges, group metadata, and DP routing errors."""
        try:
            atomic_ranges = parse_atomic_ranges(recv_req.input_extra_infos)
            session_id = (
                recv_req.session_params.id
                if recv_req.session_params is not None
                else recv_req.session_id
            )
            group_specs(recv_req.input_extra_infos, session_id)
            chunked_size = self.scheduler.chunked_prefill_size
            if chunked_size is not None and any(
                end - start > chunked_size for start, end in atomic_ranges
            ):
                raise ValueError("prefill atomic range exceeds configured chunk capacity")
            if getattr(recv_req, "omni_admission_error", None):
                raise ValueError(recv_req.omni_admission_error)
        except ValueError as error:
            return str(error)
        return None

    def admit_request(self, recv_req: Any, mm_cleanup: Any, mm_input_error: Optional[str]) -> Tuple[bool, Optional[str]]:
        """Run single-request admission gate. Returns (proceed, effective_mm_error)."""
        rejection = self.validate_generation_admission(recv_req)
        if rejection is not None:
            self.scheduler._reject_prepared_request(recv_req, rejection, 400)
            return False, mm_input_error
        bridge = self.scheduler.request_bridge
        if bridge is not None:
            if mm_input_error is not None:
                recv_req._omni_mm_input_error = mm_input_error
            if not bridge.admit(recv_req):
                mm_cleanup.pop_all()
                return False, mm_input_error
            mm_input_error = getattr(recv_req, "_omni_mm_input_error", mm_input_error)
        return True, mm_input_error

    def send_rejection(self, req: Any, output: Any) -> None:
        bridge = self.scheduler.request_bridge
        if bridge is not None:
            bridge.reject(req, output)
        else:
            self.scheduler.ipc_channels.send_to_tokenizer.send_output(output, req)

    def reject_prepared(self, req: Any, message: str, status_code: int) -> None:
        from sglang.srt.managers.io_struct import AbortReq

        self.send_rejection(
            req,
            AbortReq(
                rid=req.rid,
                finished_reason={
                    "type": "abort",
                    "status_code": status_code,
                    "message": message,
                },
            ),
        )

    def borrow_prepared(self, req: Any, transport: Any) -> None:
        req.native_output_metadata = transport.native_input_extra_infos is not None
        bridge = self.scheduler.request_bridge
        if bridge is not None:
            bridge.borrow(req, transport)

    # ------------------------------------------------------------------
    # Queue, atomic group, timeout & abort coordination
    # ------------------------------------------------------------------

    def validate_sampling_history(self, req: Any) -> bool:
        """Validate sampling-history range before enqueuing; retire on error."""
        prepare_abort, finish_abort_cls, get_request_sampling_history_range = (
            _sampling_history_imports()
        )

        try:
            get_request_sampling_history_range(
                req, vocab_size=self.scheduler.model_config.vocab_size
            )
            return True
        except ValueError as error:
            prior_abort = req.finished_reason or req.to_finish
            if isinstance(prior_abort, finish_abort_cls):
                message, status = prior_abort.message, prior_abort.status_code or 400
            else:
                message, status = str(error), 400
            prepare_abort(req, message, status_code=status)
            req.grammar = None
            retirer = getattr(self.scheduler, "request_retirer", None)
            if retirer is not None:
                retirer.retire_unadmitted(req)
            else:
                self.scheduler.retire_unadmitted_request(req)
            return False

    def abort_queued_unit_for_req(self, req_to_abort: Any, incoming_req: Any, message: str) -> bool:
        scheduler = self.scheduler
        key = req_to_abort.get_group_specs()[0]
        members = (
            [req_to_abort]
            if key is None
            else [
                req
                for req in [
                    *scheduler.waiting_queue,
                    *scheduler.grammar_manager.grammar_queue,
                    incoming_req,
                ]
                if req.get_group_specs()[0] == key
            ]
        )
        members = list({id(req): req for req in members}.values())
        abort_queued_group(scheduler, members, message, HTTPStatus.SERVICE_UNAVAILABLE)
        return any(req is incoming_req for req in members)

    def poll_expired_group_aborts(self) -> List[Any]:
        scheduler = self.scheduler
        grammar_queue = scheduler.grammar_manager.grammar_queue
        if not (scheduler.waiting_queue or grammar_queue):
            return []
        if not (
            any(req.get_group_specs()[0] is not None for req in scheduler.waiting_queue)
            or any(req.get_group_specs()[0] is not None for req in grammar_queue)
        ):
            return []
        AbortReq = _io_struct_types()[1]
        queued = (
            scheduler.waiting_queue + grammar_queue
            if grammar_queue
            else scheduler.waiting_queue
        )
        expired = expired_incomplete_groups(queued, time.perf_counter())
        if not expired:
            return []
        aborts = []
        emitted = set()
        for req in queued:
            key = req.get_group_specs()[0]
            if key in expired and key not in emitted:
                emitted.add(key)
                aborts.append(
                    AbortReq(
                        rid=req.rid,
                        abort_message="incomplete request group timed out",
                        finished_reason={
                            "type": "abort",
                            "status_code": 408,
                            "message": "incomplete request group timed out",
                        },
                    )
                )
        return aborts

    def waiting_units(self):
        return waiting_units(self.scheduler)

    def admit_group_unit(self, adder: Any, unit: tuple, running_batch: Any, running_loras: set) -> bool:
        return admit_group(self.scheduler, adder, unit, running_batch, running_loras)

    def try_admit_direct_decode(
        self,
        can_run_list: List[Any],
        admitted: List[Any],
        running_batch: Any,
        adder: Any,
    ) -> Any:
        from sglang.srt.integration.direct_decode import try_admit_direct_decode_batch

        return try_admit_direct_decode_batch(
            self.scheduler, can_run_list, admitted, running_batch, adder
        )

    def abort_invalid_prefill_req(self, req: Any, error: InvalidPrefillRange) -> None:
        abort_queued_group(self.scheduler, [req], str(error))

    def prepare_abort(self, recv_req: Any):
        """Expand atomic-group siblings for ReqList.abort and notify bridge."""
        from types import SimpleNamespace
        from sglang.srt.disaggregation.mode import DisaggregationMode

        scheduler = self.scheduler
        groups = set()
        abort_all = recv_req.abort_all
        target_rid = recv_req.rid
        all_reqs = []

        def _collect(reqs):
            for req in reqs:
                all_reqs.append(req)
                if abort_all or req.rid.startswith(target_rid):
                    key = req.get_group_specs()[0]
                    if key is not None:
                        groups.add(key)

        _collect(scheduler.collect_inflight_reqs())
        _collect(scheduler.waiting_queue)
        _collect(scheduler.grammar_manager.grammar_queue)
        if scheduler.chunked_req is not None:
            _collect((scheduler.chunked_req,))
        if scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
            _collect(scheduler.disagg_prefill_bootstrap_queue.queue)
            transfer_q = getattr(
                scheduler,
                "disagg_prefill_transfer_queue",
                getattr(scheduler, "disagg_prefill_inflight_queue", ()),
            )
            _collect(transfer_q)
        elif scheduler.disaggregation_mode == DisaggregationMode.DECODE:
            prealloc_q = scheduler.disagg_decode_prealloc_queue.queue
            transfer_q = scheduler.disagg_decode_transfer_queue.queue
            _collect(
                item.req if hasattr(item, "req") else item
                for item in (prealloc_q.items() if hasattr(prealloc_q, "items") else prealloc_q)
            )
            _collect(
                item.req if hasattr(item, "req") else item
                for item in (transfer_q.items() if hasattr(transfer_q, "items") else transfer_q)
            )
            _collect(scheduler.disagg_decode_prealloc_queue.retracted_queue)
        if scheduler.request_bridge is not None:
            scheduler.request_bridge.abort(recv_req, groups)

        extra_rids = (
            {req.rid for req in all_reqs if req.get_group_specs()[0] in groups}
            if groups
            else set()
        )

        def _matches_rid(rid: str) -> bool:
            return recv_req.matches(rid) or rid in extra_rids

        effective_req = (
            SimpleNamespace(
                rid=recv_req.rid,
                abort_all=recv_req.abort_all,
                finished_reason=recv_req.finished_reason,
                abort_message=recv_req.abort_message,
                weight_versions=recv_req.weight_versions,
                prefill_weight_versions=recv_req.prefill_weight_versions,
                matches=_matches_rid,
            )
            if extra_rids
            else recv_req
        )

        def _matches(req) -> bool:
            if abort_all or req.rid.startswith(target_rid):
                return True
            return bool(groups) and req.get_group_specs()[0] in groups

        return effective_req, _matches

    def prepare_abort_matcher(self, recv_req: Any) -> Callable[[Any], bool]:
        """Backward-compatible wrapper returning only the request predicate."""
        _, matcher = self.prepare_abort(recv_req)
        return matcher

    def finalize_aborted_running_req(self, req: Any) -> None:
        if self.scheduler.request_bridge is not None:
            req.update_finish_state()

    # ------------------------------------------------------------------
    # Forward, overlap feedback & result consumption
    # ------------------------------------------------------------------

    def resolve_batch_inputs(self, batch: Any):
        scheduler = self.scheduler
        return resolve_inputs(
            batch,
            scheduler.future_map,
            getattr(scheduler.tp_worker.model_runner, "request_cache", None),
        )

    def store_batch_feedback(self, future_indices: Any, batch_result: Any) -> None:
        store_feedback(
            getattr(self.scheduler.tp_worker.model_runner, "request_cache", None),
            future_indices,
            batch_result,
        )

    def bind_result(self, batch: Any, result: Any) -> None:
        bind_numerical_result(self.scheduler, batch, result)

    def consume_result(self, batch: Any, result: Any) -> None:
        consume_request_result(self.scheduler, batch, result)

    def accept_checkpoints(self, batch: Any) -> None:
        accept_request_checkpoints(self.scheduler, batch)

    def handle_embedding_lookup(self, recv_req: Any) -> Any:
        from sglang.srt.managers.io_struct import EmbeddingLookupReqOutput

        bridge = self.scheduler.request_bridge
        if bridge is None:
            return EmbeddingLookupReqOutput(
                rid=recv_req.rid,
                output_dict={},
                error="embedding lookup requires RequestCache",
            )
        return bridge.handle_embedding_lookup(recv_req)

    # ------------------------------------------------------------------
    # Generic stream-gated decode, overlap flush & prefix-match hooks
    # ------------------------------------------------------------------

    def _decode_ready_hook(self):
        tp_worker = getattr(self.scheduler, "tp_worker", None)
        model_runner = getattr(tp_worker, "model_runner", None)
        model = getattr(model_runner, "model", None)
        hook = getattr(model, "ready_decode_rows", None)
        return hook if callable(hook) else None

    def has_deferred_decode_batch(self) -> bool:
        batch = self._excluded_decode_batch
        return batch is not None and not batch.is_empty()

    def extra_inflight_batches(self) -> List[Any]:
        batch = self._excluded_decode_batch
        return [batch] if batch is not None else []

    def should_yield_for_deferred_decode(self) -> bool:
        return (
            not self.scheduler.running_batch.is_empty()
            and self._decode_ready_hook() is not None
        )

    @staticmethod
    def _split_excluded_decode_rows(batch: Any, excluded_rows: List[int]) -> Any:
        if batch.forward_mode is not None and batch.forward_mode.is_extend():
            batch.extend_lens = None
            batch.prefix_lens = None
            batch.extend_logprob_start_lens = None
            batch.extend_num_tokens = None
        excluded = copy.copy(batch)
        excluded.reqs = list(batch.reqs)
        if batch.multimodal_inputs is not None:
            excluded.multimodal_inputs = list(batch.multimodal_inputs)
        if batch.sampling_info is not None:
            sampling_info = copy.copy(batch.sampling_info)
            orch = getattr(sampling_info, "penalizer_orchestrator", None)
            if orch is not None:
                new_orch = copy.copy(orch)
                new_orch.batch = excluded
                new_pens = {}
                for cls, pen in orch.penalizers.items():
                    copied = copy.copy(pen)
                    copied._orchestrator_ref = weakref.ref(new_orch)
                    new_pens[cls] = copied
                new_orch.penalizers = new_pens
                sampling_info.penalizer_orchestrator = new_orch
            excluded.sampling_info = sampling_info
        excluded.filter_batch(keep_indices=excluded_rows)
        return excluded

    def merge_deferred_decode_batch(self, running_batch: Any) -> Any:
        excluded = self._excluded_decode_batch
        if excluded is None:
            return running_batch
        self._excluded_decode_batch = None
        if excluded.is_empty():
            return running_batch
        if running_batch.is_empty():
            return excluded
        running_batch.merge_batch(excluded)
        return running_batch

    def restore_deferred_decode_batch_inplace(self, batch: Any) -> None:
        excluded = self._excluded_decode_batch
        if excluded is not None:
            batch.merge_batch(excluded)
            self._excluded_decode_batch = None

    def filter_ready_decode_rows(
        self,
        batch: Any,
        *,
        check_mem: bool = False,
    ) -> bool:
        """Defer not-yet-ready decode rows into a holding batch; returns False if none can run."""
        ready_hook = self._decode_ready_hook()
        if ready_hook is None or batch.is_empty():
            return True
        ready_rows = ready_hook(batch)
        if len(ready_rows) >= batch.batch_size():
            return True
        if not ready_rows:
            return False
        ready_set = set(ready_rows)
        excluded_rows = [
            idx for idx in range(batch.batch_size()) if idx not in ready_set
        ]
        if check_mem and excluded_rows and not batch.check_decode_mem(selected_indices=ready_rows):
            batch.batch_is_full = False
            return False
        if excluded_rows:
            self._excluded_decode_batch = self._split_excluded_decode_rows(
                batch, excluded_rows
            )
            batch.filter_batch(keep_indices=ready_rows)
        return True

    def should_disable_overlap_for_batch(self, is_extend_fn: Callable[[Any], bool]) -> bool:
        scheduler = self.scheduler
        return bool(
            self._flush_prefill_before_decode
            and len(scheduler.result_queue) > 0
            and is_extend_fn(scheduler.result_queue[0][0])
        )

    def init_req_next_round_input(self, req: Any, *, defer_cow_slot: bool = False) -> None:
        scheduler = self.scheduler
        if defer_cow_slot:
            req.init_next_round_input(scheduler.tree_cache, defer_cow_slot=True)
        else:
            req.init_next_round_input(scheduler.tree_cache)
        if (
            req.return_hidden_states
            and req.prefix_len > 0
            and not getattr(scheduler.server_args, "enable_omni_kv_cache", False)
        ):
            req.prefix_len = 0
            req.last_node = scheduler.tree_cache.root_node_handle(req.extra_key)
            req.kv.cache_protected_len = 0


_STREAM_RAMP_CACHE: Optional[Tuple[str, Tuple[int, ...]]] = None


def effective_stream_interval(base_interval: int, send_token_offset: int) -> int:
    """Resolve progressive stream flush interval (e.g. 1,4 -> base_interval)."""
    global _STREAM_RAMP_CACHE
    if base_interval <= 1:
        return base_interval
    raw = (
        os.environ.get("SGLANG_STREAM_RAMP_INTERVALS")
        or os.environ.get("OMNI_FLOW_STREAM_RAMP_INTERVALS", "")
    ).strip()
    cached = _STREAM_RAMP_CACHE
    if cached is not None and cached[0] == raw:
        ramp = cached[1]
    else:
        if not raw:
            ramp = ()
        else:
            values: List[int] = []
            for token in raw.split(","):
                token = token.strip()
                if not token:
                    continue
                try:
                    val = int(token)
                except ValueError:
                    values = []
                    break
                if val <= 0:
                    values = []
                    break
                values.append(val)
            ramp = tuple(values)
        _STREAM_RAMP_CACHE = (raw, ramp)
    if not ramp:
        return base_interval
    emitted = 0
    for step in ramp:
        if send_token_offset <= emitted:
            return min(base_interval, step)
        emitted += step
    return base_interval

def filter_ready_stream_reqs(
    request_bridge: Any,
    reqs: List[Any],
    *,
    is_generation: bool,
    skip_req: Any = None,
) -> List[Any]:
    """Gate output streaming on bridge readiness while dropping overlap overshoots."""
    if request_bridge is None:
        return reqs
    if is_generation:
        reqs = [
            req
            for req in reqs
            if req is not skip_req and not (req.finished() and req.finished_output)
        ]
    return request_bridge.ready_outputs(reqs)


def publish_stream_outputs(request_bridge: Any, selected: List[Any]) -> List[Any]:
    """Publish selected generation outputs and re-check bridge readiness."""
    if request_bridge is None:
        return selected
    request_bridge.publish_outputs(selected)
    return request_bridge.ready_outputs(selected)


def recv_scoped_rpc_requests(
    *,
    native_rpc_ingress: Any,
    stage_rpc: bool,
    frontend_rpc_group: Any,
    recv_from_rpc: Any,
    max_recv_per_poll: int,
    recv_limit_reached: Callable[[int], bool],
) -> List[Any]:
    """Read scoped/stage-local RPC requests on the ingress leader and broadcast."""
    if native_rpc_ingress is not None:
        return native_rpc_ingress.drain(
            sys.maxsize if max_recv_per_poll < 0 else max_recv_per_poll
        )
    group = get_parallel().tp_group if stage_rpc else frontend_rpc_group
    if group is None:
        return []
    requests = [] if group.rank_in_group == 0 else None
    if requests is not None:
        while not recv_limit_reached(len(requests)):
            try:
                request = recv_rpc_request(recv_from_rpc, zmq.NOBLOCK)
            except zmq.Again:
                break
            if stage_rpc and (
                not request.rpc_stage_local or request.rpc_correlation is None
            ):
                raise ValueError(
                    "stage RPC ingress requires a correlated stage-local request"
                )
            requests.append(request)
    if group.world_size > 1:
        requests = broadcast_pyobj(
            requests, group.rank, group.cpu_group, src=group.ranks[0]
        )
    return requests


class _IntakeSegmentBuffer:
    """Batches consecutive validated generation DTOs for native cohort admission."""

    __slots__ = ("scheduler", "admit_batch", "segment")

    def __init__(self, scheduler: Any) -> None:
        self.scheduler = scheduler
        self.admit_batch = getattr(
            getattr(scheduler, "request_bridge", None), "admit_batch", None
        )
        self.segment: List[Any] = []

    @property
    def enabled(self) -> bool:
        return self.admit_batch is not None

    def flush(self) -> None:
        if not self.segment:
            return
        try:
            self.admit_batch(self.segment)
        except BaseException as primary:
            cleanup_errors = []
            for tokenized_req in self.segment:
                try:
                    self.scheduler._input_transport_cleanup(tokenized_req).close()
                except BaseException as error:
                    cleanup_errors.append(error)
            if cleanup_errors:
                raise BaseExceptionGroup(
                    "native intake and numerical transport cleanup failed",
                    [primary, *cleanup_errors],
                ) from None
            raise
        finally:
            self.segment.clear()

    def try_buffer(self, recv_req: Any, vmm_errors: Any) -> bool:
        if self.admit_batch is None:
            return False
        _, _, tokenized_req_cls, batch_tokenized_req_cls = _io_struct_types()
        if not isinstance(recv_req, (tokenized_req_cls, batch_tokenized_req_cls)):
            return False
        scheduler = self.scheduler
        numerical_inputs = scheduler._tokenized_requests(recv_req)
        errors = vmm_errors or [None] * len(numerical_inputs)
        for tokenized_req, error in zip(numerical_inputs, errors, strict=True):
            with scheduler._input_transport_cleanup(tokenized_req) as cleanup:
                rejection = scheduler._generation_admission_error(tokenized_req)
                if rejection is not None:
                    self.flush()
                    scheduler._reject_prepared_request(tokenized_req, rejection, 400)
                    continue
                if error is not None:
                    tokenized_req._omni_mm_input_error = error
                self.segment.append(tokenized_req)
                cleanup.pop_all()
        return True
