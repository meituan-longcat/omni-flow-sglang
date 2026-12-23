"""Prepared output descriptors for embedded consumers; ownership stays in native MM."""
from __future__ import annotations
from typing import TYPE_CHECKING, Optional, Sequence
import torch

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

def _use_compact_hidden_state_transport(req: Req) -> bool:
    """Use request-prepared tensor outputs for embedded backend consumers.

    The backend declares this capability with preallocated MM output grants.
    Standalone public SGLang clients use their ordinary response schema.
    """

    extra = getattr(req, "input_extra_infos", None) or {}
    if isinstance(extra, (list, tuple)):
        extra = extra[0] if extra else {}
    return bool(
        isinstance(extra, dict)
        and extra.get("_omni_compact_hidden_state_transport")
    )


def _has_active_compact_hidden_state_transport(reqs: Sequence[Req]) -> bool:
    """Whether this batch contains a consumer of FULL compact states."""

    return any(
        req.return_hidden_states and _use_compact_hidden_state_transport(req)
        for req in reqs
    )


def validate_legacy_customized_tensor(req: Req, elem) -> None:
    """Reject embedded omni_flow tensor customized_info without native binding."""
    info = getattr(req, "input_extra_infos", None) or {}
    if isinstance(info, (list, tuple)):
        info = info[0] if info else {}
    if isinstance(info, dict) and info.get("omni_flow") is not None:
        raise RuntimeError(
            "embedded customized outputs require a native numerical source binding"
        )


def should_store_prefill_hidden_state(
    req: Req,
    *,
    capture_hidden_mode,
    should_commit_output: bool,
    discard_finish_reason,
) -> bool:
    if discard_finish_reason is not None:
        return False
    if _use_compact_hidden_state_transport(req) or (
        capture_hidden_mode.is_full() and req.return_hidden_states is True
    ):
        return not req.finished() and not req.is_retracted
    return should_commit_output


def _collect_compact_prefill_hidden_state(
    req: Req,
    hidden_states: Optional[torch.Tensor],
    offset: int,
    extend_input_len: Optional[int],
    *,
    should_collect: bool = True,
    row_stride: Optional[int] = None,
    source_start: Optional[int] = None,
) -> int:
    """Collect one request slice and return the next flat-batch cursor.

    ``LogitsProcessorOutput.hidden_states`` is laid out in ``batch.reqs``
    order, including requests which are terminal, retracted, non-compact, or
    did not ask to return hidden states. The cursor must therefore advance for
    *every* request row even when this helper deliberately does not retain that
    request's slice. ``extend_input_len`` must be the immutable value captured
    beside this particular forward result: overlap scheduling is allowed to
    mutate ``Req.extend_input_len`` for the next chunk before CPU output
    processing starts.

    ``row_stride`` is present only when FULL capture used one uniform padded
    block per request. In that layout the retained slice still has
    ``extend_input_len`` rows, while the cursor advances over the complete
    padded block. Compact consumers receive completed ranges in Backend-owned
    storage. The original native numerical scope captures each new slice
    before its publication agreement; this helper only checks numerical layout.
    """

    compact = _use_compact_hidden_state_transport(req)
    if extend_input_len is None:
        if compact:
            raise RuntimeError(
                "compact hidden-state transport requires an immutable "
                "extend-input-length snapshot"
            )
        extend_input_len = req.extend_input_len
    if hidden_states is None:
        if should_collect and req.return_hidden_states and compact:
            # Compact transport is an explicit request contract. Silently
            # producing an empty list here would surface much later as a bridge
            # shape error and hide a missing FULL hidden-state capture.
            raise RuntimeError(
                "compact hidden-state transport received no hidden-state tensor"
            )
        return offset
    length = int(extend_input_len)
    if length < 0:
        raise RuntimeError("extend-input-length snapshot must be non-negative")
    physical_rows = length if row_stride is None else int(row_stride)
    if physical_rows < length:
        raise RuntimeError(
            "hidden-state row stride is shorter than the request extend length"
        )
    end = offset + length
    next_offset = offset + physical_rows
    if next_offset > hidden_states.shape[0]:
        # Tensor slicing truncates an oversized upper bound without warning.
        # Reject it here so one corrupt length cannot shift every later
        # request's cursor and attach another request's rows to this response.
        raise RuntimeError(
            "hidden-state tensor is shorter than the immutable extend-length "
            f"layout: need {next_offset} rows, have {hidden_states.shape[0]}"
        )
    if should_collect and req.return_hidden_states and compact:
        if getattr(req, "native_prepared_request", None) is None:
            raise RuntimeError("compact hidden states require the native numerical output binding")
        # The native numerical scope already captured the source with its
        # original typed writer/fence. Response DTOs are projected by the same
        # native scheduler after its publication agreement.
    return next_offset


def _validate_compact_prefill_hidden_state_layout(
    reqs: Sequence[Req],
    hidden_states: Optional[torch.Tensor],
    extend_input_len_per_req: Optional[Sequence[int]],
) -> Optional[int]:
    """Validate FULL-capture rows and return an optional padded row stride.

    FULL hidden-state capture normally flattens requests back-to-back, but a
    padded CUDA-graph path instead reserves one uniform fixed-width block per
    request. These are the only two layouts produced by SGLang's FULL capture:
    dense rows equal ``sum(extend_lens)``; padded rows equal
    ``batch_size * padded_static_len``. Return that unambiguous uniform stride
    so the collector skips padding between requests without copying it.
    """

    compact_reqs = tuple(
        req
        for req in reqs
        if req.return_hidden_states and _use_compact_hidden_state_transport(req)
    )
    if not compact_reqs:
        return None
    if hidden_states is None:
        raise RuntimeError(
            "compact hidden-state transport received no hidden-state tensor"
        )
    if extend_input_len_per_req is None:
        raise RuntimeError(
            "compact hidden-state transport requires immutable extend-input "
            "lengths for the complete batch"
        )
    if len(extend_input_len_per_req) != len(reqs):
        raise RuntimeError(
            "compact hidden-state extend-length count does not match batch: "
            f"{len(extend_input_len_per_req)} != {len(reqs)}"
        )
    lengths = tuple(int(value) for value in extend_input_len_per_req)
    if any(value < 0 for value in lengths):
        raise RuntimeError("extend-input-length snapshots must be non-negative")
    expected_rows = sum(lengths)
    actual_rows = int(hidden_states.shape[0])
    if actual_rows == expected_rows:
        return None
    batch_size = len(lengths)
    if batch_size and actual_rows % batch_size == 0:
        row_stride = actual_rows // batch_size
        if row_stride >= max(lengths, default=0):
            return row_stride
    raise RuntimeError(
        "compact hidden-state tensor is neither dense nor uniformly padded: "
        f"logical_rows={expected_rows} physical_rows={actual_rows} "
        f"batch_size={batch_size}"
    )
