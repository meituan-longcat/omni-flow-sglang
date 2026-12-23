"""External terminal ownership must not schedule a cleanup decode."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import AbortReq
from sglang.srt.managers.schedule_batch import FINISH_ABORT, Req, ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler


def request(rid, group=None):
    req = Req.__new__(Req)
    req.rid = rid
    req.finished_reason = None
    req.to_finish = None
    req.beam_group = None
    req.get_group_specs = lambda: (group, None)
    req.release_mm_inputs_on_abort = Mock()
    return req


def scheduler(reqs, bridge):
    from sglang.srt.managers.scheduler_components.request_list import IndexedReqList, ListKind

    owner = Scheduler.__new__(Scheduler)
    owner.request_bridge = bridge
    owner.collect_inflight_reqs = lambda: reqs
    owner.waiting_queue = IndexedReqList(ListKind.WAITING)
    owner.grammar_manager = SimpleNamespace(
        grammar_queue=IndexedReqList(ListKind.GRAMMAR), abort_requests=Mock()
    )
    owner.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    owner.prefill_launched_reqs = IndexedReqList(ListKind.PREFILL_LAUNCHED)
    owner.running_reqs = IndexedReqList(ListKind.DECODING)
    owner.disagg_prefill_bootstrap_queue = None
    owner.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
    owner.disagg_decode_prealloc_queue = None
    owner.disagg_decode_transfer_queue = None
    owner.hisparse_coordinator = None
    owner.uocr_runtime = None
    owner.deferred_responses = SimpleNamespace(request_lists=lambda: {})
    owner.decode_offload_manager = None
    owner.disaggregation_mode = None
    owner.mm_receiver = None
    owner.dllm_config = None
    return owner


@pytest.mark.parametrize("message", [None, "deadline exceeded"])
def test_external_abort_excludes_rows_before_another_forward(message):
    selected = request("selected")
    untouched = request("other")
    bridge = Mock()
    owner = scheduler([selected, untouched], bridge)
    abort = AbortReq(rid=selected.rid, abort_message=message)
    owner.abort_request(abort)
    bridge.abort.assert_called_once_with(abort, set())
    assert selected.finished()
    assert isinstance(selected.finished_reason, FINISH_ABORT)
    assert selected.to_finish is None
    assert not untouched.finished()
    # Marking the DTO cannot claim physical completion or free media inputs.
    selected.release_mm_inputs_on_abort.assert_not_called()
    assert bridge.method_calls == [("abort", (abort, set()), {})]
    # The real selector must discard the cancelled row without another decode.
    batch = ScheduleBatch.__new__(ScheduleBatch)
    batch.reqs = [selected]
    batch.filter_batch()
    assert batch.is_empty()


def test_external_group_abort_excludes_every_member_but_not_other_groups():
    group = ("group", "generation")
    first, peer, other = request("first", group), request("peer", group), request("other")
    owner = scheduler([first, peer, other], Mock())
    owner.abort_request(AbortReq(rid="first"))
    assert first.finished() and peer.finished()
    assert not other.finished()


def test_engine_owned_abort_keeps_its_existing_cleanup_decode():
    req = request("plain")
    scheduler([req], None).abort_request(AbortReq(rid=req.rid))
    assert not req.finished()
    assert isinstance(req.to_finish, FINISH_ABORT)
