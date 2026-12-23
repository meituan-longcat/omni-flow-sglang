"""Malformed sampling history is rejected per request before scheduler queues."""

from array import array
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.schedule_batch import FINISH_ABORT, Req
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.session.session_controller import Session
from sglang.srt.managers.scheduler_components.output_streamer import SchedulerOutputStreamer
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.sampling.sampling_params import SAMPLING_HISTORY_KEY, SamplingParams


def request(kind="valid"):
    params = SamplingParams(
        frequency_penalty=0.25,
        custom_params={SAMPLING_HISTORY_KEY: {"start": 2, "end": 4}},
    )
    req = Req("history-" + kind, "", array("q", [0, 0, 2, 2]), params, vocab_size=16)
    if kind == "shape":
        params.custom_params[SAMPLING_HISTORY_KEY] = [2, 4]
    elif kind == "bounds":
        params.custom_params[SAMPLING_HISTORY_KEY]["end"] = 5
    elif kind == "vocabulary":
        req.origin_input_ids[3] = 16
    elif kind == "padding":
        req.origin_input_ids = array("q", [0, 0, 99, 2, 2])
    elif kind == "truncation":
        req.origin_input_ids = req.origin_input_ids[:-1]
    elif kind == "input_embeds":
        req.input_embeds = [[1.0]] * 4
    elif kind == "already_aborted":
        req.to_finish = FINISH_ABORT("original input failure", status_code=413)
        req.origin_input_ids = array("q", [0])
    return req


class RecordingStreamer(SchedulerOutputStreamer):
    def _stream_output_generation(self, reqs, return_logprob, skip_req):
        self.outputs = getattr(self, "outputs", []) + [
            (req.rid, req.finished_reason.to_json()) for req in reqs
        ]


def scheduler(bridge, mode=DisaggregationMode.NULL):
    from sglang.srt.managers.scheduler_components.request_list import IndexedReqList, ListKind
    from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
    class _ModelConfig:
        vocab_size = 16
        num_key_value_heads = 1
        hf_config = SimpleNamespace()
        model_path = ""
        revision = None
        is_draft_model = False

    owner = Scheduler.__new__(Scheduler)
    owner.model_config = _ModelConfig()
    owner.enable_priority_scheduling = False
    owner.disaggregation_mode = mode
    owner.max_queued_requests = None
    owner.processed_tokens_counter = 0
    owner.waiting_queue = IndexedReqList(ListKind.WAITING)
    owner._prefetch_kvcache = Mock()
    owner.tree_cache = SimpleNamespace(finish=Mock())
    owner.beam_coordinator = BeamCoordinator(
        model_config=owner.model_config, spec_algorithm=None, dllm_enabled=False,
        max_req_len=32, req_to_token_pool=None, token_to_kv_pool_allocator=None,
        tree_cache=None, future_map=None,
    )
    owner.request_bridge = SimpleNamespace(ready_outputs=Mock(side_effect=lambda reqs: reqs)) if bridge else None
    from unittest.mock import patch as _patch
    with _patch(
        "sglang.srt.managers.scheduler_components.output_streamer.get_observability",
        return_value=SimpleNamespace(enable_metrics=False),
    ):
        owner.output_streamer = RecordingStreamer(
            send_to_detokenizer=None, tree_cache=owner.tree_cache,
            server_args=None, is_generation=True, spec_algorithm=None,
            disaggregation_mode=mode, enable_hicache_storage=lambda: False,
            skip_tokenizer_init=False,
            request_bridge=owner.request_bridge,
        )
    owner.ipc_channels = SimpleNamespace(send_to_tokenizer=SimpleNamespace(send_output=Mock()))
    owner.disagg_prefill_bootstrap_queue = SimpleNamespace(add=Mock())
    owner.disagg_decode_prealloc_queue = SimpleNamespace(add=Mock())
    owner.invariant_checker = SimpleNamespace(expect_output=Mock())
    owner.request_retirer = RequestRetirer(
        tree_cache=owner.tree_cache,
        beam_coordinator=owner.beam_coordinator,
        hisparse_coordinator=None,
        uocr_runtime=None,
        send_abort_output=Mock(),
        stream_output=owner.output_streamer.stream_output,
    )
    return owner


@pytest.mark.parametrize("bridge", [False, True])
@pytest.mark.parametrize("kind", ["shape", "bounds", "vocabulary", "padding", "truncation", "input_embeds", "already_aborted"])
def test_invalid_range_rejected_and_next_valid_request_still_admitted(bridge, kind):
    owner = scheduler(bridge)
    bad = request(kind)
    # Run the actual scheduler admission/rejection/cache-cleanup methods.
    owner._add_request_to_queue(bad)
    assert list(owner.waiting_queue) == []
    owner._prefetch_kvcache.assert_not_called()
    owner.tree_cache.finish.assert_called_once()
    assert owner.tree_cache.finish.call_args.args[0] is bad.cache_request_handle
    assert bad.finished()
    assert bad.grammar is None
    assert owner.output_streamer.outputs == [
        (bad.rid, bad.finished_reason.to_json())
    ]
    output = bad.finished_reason.to_json()
    assert output["type"] == "abort"
    assert output["status_code"] == (413 if kind == "already_aborted" else 400)
    if kind == "already_aborted":
        assert output["message"] == "original input failure"
    if bridge:
        owner.request_bridge.ready_outputs.assert_called_once_with([bad])
    good = request()
    owner._add_request_to_queue(good)
    assert list(owner.waiting_queue) == [good]
    owner._prefetch_kvcache.assert_called_once_with(good)
    assert len(owner.output_streamer.outputs) == 1


@pytest.mark.parametrize("mode", [DisaggregationMode.PREFILL, DisaggregationMode.DECODE])
def test_pd_invalid_range_never_enters_transfer_queue(mode):
    owner = scheduler(True, mode)
    owner._add_request_to_queue(request("bounds"))
    owner.disagg_prefill_bootstrap_queue.add.assert_not_called()
    owner.disagg_decode_prealloc_queue.add.assert_not_called()
    good = request()
    owner._add_request_to_queue(good)
    if mode == DisaggregationMode.PREFILL:
        owner.disagg_prefill_bootstrap_queue.add.assert_called_once_with(good, 1)
    else:
        owner.disagg_decode_prealloc_queue.add.assert_called_once_with(good, is_retracted=False)


@pytest.mark.parametrize("retracted", [False, True])
@pytest.mark.parametrize("kind", ["bounds", "padding", "truncation"])
def test_rejection_retires_actual_beam_and_streaming_session_state(retracted, kind):
    owner = scheduler(True)
    bad = request(kind)
    bad.grammar = object()
    session = Session(64, session_id="streaming-state", streaming=True)
    session._inflight = True
    bad.session = session
    group = BeamGroup(beam_width=2, max_new_tokens=8)
    group.leader = bad
    group._pending_steps.append((1, object()))
    bad.beam_group = group
    owner.beam_coordinator._num_live_groups = 1
    owner._add_request_to_queue(bad, is_retracted=retracted)
    assert bad.finished() and bad.finished_reason.to_json()["type"] == "abort"
    assert not session._inflight and bad.session is None
    assert group.retired and group._pending_steps == []
    assert owner.beam_coordinator._num_live_groups == 0
    assert bad.grammar is None
    assert list(owner.waiting_queue) == []
    # Repeated retirement never decrements the live group a second time.
    owner.beam_coordinator.retire_group(bad)
    assert owner.beam_coordinator._num_live_groups == 0


def test_rejection_output_remains_pending_under_existing_bridge_completion_gate():
    owner = scheduler(True)
    owner.request_bridge.ready_outputs.side_effect = lambda reqs: []
    bad = request("bounds")
    owner._add_request_to_queue(bad)
    assert bad.finished()
    assert not hasattr(owner.output_streamer, "outputs")
    # The existing bridge's readiness signal admits the terminal output later.
    owner.request_bridge.ready_outputs.side_effect = lambda reqs: reqs
    owner.output_streamer.stream_output([bad], False)
    assert owner.output_streamer.outputs == [(bad.rid, bad.finished_reason.to_json())]
