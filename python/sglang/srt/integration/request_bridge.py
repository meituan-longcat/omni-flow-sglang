"""Versioned request-adapter boundary with no import-time OmniFlow dependency.

The selected RequestCache supplies the implementation at startup. The engine
owns scheduling and compute; the adapter owns only translation to its resource
runtime. No executor or resource ownership is implemented in this module.
"""
import json
import math
from typing import Optional, Protocol

import msgspec

from sglang.srt.arg_groups.arg_utils import A


class ExternalResources(msgspec.Struct):
    _NS_PATH = "external_resources"

    async_rpc_adapter: A[Optional[str], "Explicit module:object AsyncRpcAdapter binding for native stage-local RPC; default disabled."] = None

    enable_request_cache: A[bool, "Enable the selected external request input/output adapter."] = False
    enable_omni_kv_cache: A[bool, "Borrow KV slots from the external resource owner."] = False
    request_cache_config: A[str, "JSON configuration for the selected RequestCache adapter."] = "{}"
    kv_pool_token_share: A[Optional[float], "Positive finite share for external KV capacity negotiation."] = None


BRIDGE_VERSION = 1


class RequestBridge(Protocol):
    """Startup-bound adapter over the original resource owner.

    A native generation adapter additionally exposes ``admit_batch(requests)``:
    the scheduler passes a consecutive validated segment of its existing intake
    batch, flushing before controls. The adapter performs one original-group
    agreement before admission. Inline ``admit`` remains the SG single-input
    boundary and the RPC-only adapter's explicit rejection boundary.

    Deferred ownership lasts until rejection or one scheduler-thread resume.
    No Python resource queue or paired deferred-method dispatch is retained.
    """
    version: int

    @property
    def pending(self) -> bool: ...
    def serving_participants(self) -> list: ...
    def handle_embedding_lookup(self, request): ...
    def poll(self) -> None: ...
    def wait_for_progress(self) -> None: ...
    def admit(self, request) -> bool: ...
    def borrow(self, request, transport) -> None: ...
    def reject(self, request, output) -> None: ...
    def abort(self, request, groups) -> None:
        """Close compute admission for matched requests and retain their drain.

        The scheduler marks running DTOs finished without a cleanup forward.
        The adapter still owns physical completion, terminal delivery and
        resource recycling; marking a DTO is not a completion acknowledgement.
        """
        ...
    def ready_outputs(self, requests) -> list: ...
    def publish_outputs(self, requests) -> None: ...
    def log_output(self, request, logger) -> None: ...
    def submit_rpc(self, request, callback) -> None: ...


def validate_request_bridge_args(args):
    from sglang.srt.arg_groups.overrides import resolving_view
    from sglang.srt.integration.rpc import resolve_async_rpc_adapter
    args = resolving_view(args)
    rpc_adapter = resolve_async_rpc_adapter(args)
    share = args.kv_pool_token_share
    if share is not None and (not math.isfinite(share) or share <= 0):
        raise ValueError("kv_pool_token_share must be positive and finite")
    config = json.loads(args.request_cache_config)
    if not isinstance(config, dict):
        raise ValueError("request_cache_config must be a JSON object")
    enabled = args.enable_request_cache or args.enable_omni_kv_cache
    if enabled and args.pp_size > 1 and rpc_adapter is None:
        raise ValueError(
            "external pipeline resources require an explicit async_rpc_adapter "
            "for complete stage preparation and physical terminal drain"
        )
    if (enabled and getattr(args, "enable_priority_scheduling", False)
            and not getattr(args, "disable_priority_preemption", False)):
        raise ValueError(
            "external request resources do not support retract/resume; "
            "priority scheduling requires disable_priority_preemption"
        )


def create_request_bridge(scheduler, cache_type):
    validate_request_bridge_args(scheduler.server_args)
    args = scheduler.server_args
    if not (args.enable_request_cache or args.enable_omni_kv_cache):
        return None
    if cache_type is None:
        raise RuntimeError("external request resources require a RequestCache adapter")
    factory = getattr(cache_type.get_instance(), "create_scheduler_bridge", None)
    if factory is None:
        raise RuntimeError("RequestCache must implement create_scheduler_bridge")
    bridge = factory(scheduler)
    if getattr(bridge, "version", None) != BRIDGE_VERSION:
        raise RuntimeError("incompatible scheduler request bridge version")
    return bridge
