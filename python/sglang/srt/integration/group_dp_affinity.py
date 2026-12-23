"""Bounded group routing state, independent of worker selection and sockets."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

from sglang.srt.integration.request_groups import group_specs

logger = logging.getLogger(__name__)


@dataclass
class _GroupDPAffinity:
    target_rank: int
    expected_size: int
    member_rids: set[str] = field(default_factory=set)
    expires_at: float = 0.0
    reject_until: float = 0.0


class GroupDPAffinityMixin:
    group_affinity_timeout: float
    group_affinity_capacity: int

    def _group_capacity_error(self, req):
        spec = self._group_dispatch_spec(req)
        if spec is None:
            return None
        key, _ = spec
        state = self._group_affinity_state()
        entry = state.get(key)
        if entry is not None and entry.reject_until:
            return "Request group routing expired; retry the complete group."
        if key not in state and len(state) >= self.group_affinity_capacity:
            return "Too many incomplete request groups; retry the complete group."
        return None

    @staticmethod
    def _group_dispatch_spec(req) -> Optional[Tuple[Tuple[str, str], int]]:
        """Return the scheduler group identity visible at the DPC boundary."""
        from sglang.srt.managers.io_struct import unwrap_from_pickle

        # The DPC forwards tokenized structs before RequestReceiver unwraps
        # opaque fields. Inspect a materialized view without mutating the wire.
        extra = getattr(req, "native_input_extra_infos", None)
        legacy = getattr(req, "input_extra_infos", None)
        if extra is not None:
            # Rust's primary frontend sends the plain append-only column.
            # Preserve the same group routing contract before scheduler
            # unwrapping, without turning it into a Pickle payload. Conflicting
            # columns remain the scheduler's structured admission error.
            if legacy is not None and legacy is not extra:
                return None
        else:
            extra = unwrap_from_pickle(legacy)
        if not isinstance(extra, dict):
            return None
        scope = extra.get("group_scope")
        if scope is None:
            scope = getattr(req, "session_id", None)
            session_params = getattr(req, "session_params", None)
            if scope is None and session_params is not None:
                scope = getattr(session_params, "id", None)
        try:
            key, size = group_specs(extra, session_id=scope)
        except ValueError:
            # Malformed metadata remains the scheduler's structured-error
            # responsibility, not a reason to terminate the DPC event loop.
            return None
        # A singleton needs no affinity state.
        return (key, size) if key is not None and size > 1 else None

    def _group_affinity_state(self) -> dict[Tuple[str, str], _GroupDPAffinity]:
        # Unit tests and embedders may construct the controller via __new__.
        state = getattr(self, "_group_dp_affinity", None)
        if state is None:
            state = self._group_dp_affinity = {}
        now = time.monotonic()
        tombstone_lifetime = max(self.group_affinity_timeout, 1.0)
        for key, entry in list(state.items()):
            if entry.reject_until:
                if entry.reject_until <= now:
                    del state[key]
            elif entry.expires_at <= now:
                # Never forget an incomplete group's rank and immediately
                # route a late sibling elsewhere. Reject it for another
                # bounded window while the scheduler expires the first member.
                entry.reject_until = now + tombstone_lifetime
        return state

    def _existing_group_target(self, req) -> Optional[int]:
        spec = self._group_dispatch_spec(req)
        if spec is None:
            return None
        key, expected_size = spec
        entry = self._group_affinity_state().get(key)
        if entry is None or entry.reject_until:
            return None
        if entry.expected_size != expected_size:
            # The scheduler will return the structured metadata error. Do not
            # let malformed metadata kill the DPC before every member reaches
            # that scheduler; preserve the first member's affinity meanwhile.
            logger.warning(
                "Request group %r changed group_size from %d to %d; "
                "keeping its DP affinity and original completion size.",
                key,
                entry.expected_size,
                expected_size,
            )
        explicit_rank = getattr(req, "routed_dp_rank", None)
        if explicit_rank is not None and explicit_rank != entry.target_rank:
            # An explicit route may already own resources on that replica.
            # Silently changing it can execute against another rank's KV.
            # Keep group affinity only to deliver the structured rejection;
            # the scheduler rejects it before external resource admission.
            req.omni_admission_error = (
                f"Request group's DP rank {entry.target_rank} conflicts with "
                f"explicit routed_dp_rank={explicit_rank}; retry the complete group."
            )
            logger.warning(
                "Request group %r is pinned to DP rank %d; rejecting conflicting "
                "routed_dp_rank=%r from member %r.",
                key,
                entry.target_rank,
                explicit_rank,
                getattr(req, "rid", ""),
            )
        return entry.target_rank

    def _record_group_dispatch(self, req, target_rank: int) -> None:
        if getattr(req, "omni_admission_error", None):
            return
        spec = self._group_dispatch_spec(req)
        if spec is None:
            return
        key, expected_size = spec
        state = self._group_affinity_state()
        entry = state.get(key)
        if entry is None:
            if len(state) >= self.group_affinity_capacity:
                raise RuntimeError("group affinity must be reserved before dispatch")
            entry = state[key] = _GroupDPAffinity(
                target_rank=int(target_rank),
                expected_size=expected_size,
            )
        elif entry.target_rank != target_rank:
            raise RuntimeError(
                f"request group {key!r} changed DP target from "
                f"{entry.target_rank} to {target_rank}"
            )
        rid = str(getattr(req, "rid", ""))
        entry.member_rids.add(rid)
        entry.expires_at = (
            time.monotonic() + self.group_affinity_timeout
            if self.group_affinity_timeout > 0
            else float("inf")
        )
        if len(entry.member_rids) >= entry.expected_size:
            del state[key]


class GroupDPRouter(GroupDPAffinityMixin):
    """Composable DP group-affinity router decoupled from DataParallelController."""

    def __init__(
        self,
        *,
        timeout: Optional[float] = None,
        capacity: int = 4096,
    ) -> None:
        from sglang.srt.integration.request_groups import INCOMPLETE_GROUP_TIMEOUT_SECONDS

        self.group_affinity_timeout = (
            INCOMPLETE_GROUP_TIMEOUT_SECONDS if timeout is None else timeout
        )
        self.group_affinity_capacity = capacity
        self._group_dp_affinity = {}

    def resolve_target(self, controller, req) -> Optional[int]:
        """Resolve group affinity or explicit routed_dp_rank; reject unavailable targets."""
        req.omni_admission_error = self._group_capacity_error(req)
        rank = self._existing_group_target(req)
        if rank is not None:
            if rank not in controller._active_workers or controller.workers[rank] is None:
                controller._reject_unavailable_dp_route(
                    req, "Request group's DP worker was removed; retry the complete group."
                )
                return -1, True
            return rank, True
        if req.routed_dp_rank is not None:
            rank = req.routed_dp_rank
            if (
                rank < 0
                or rank >= len(controller.workers)
                or rank not in controller._active_workers
                or controller.workers[rank] is None
            ):
                controller._reject_unavailable_dp_route(
                    req, f"DP rank {rank} is not active; retry with an available replica."
                )
                return -1, False
            return rank, False
        return None, False

    def record_dispatch(self, req, target_rank: int) -> None:
        self._record_group_dispatch(req, target_rank)
