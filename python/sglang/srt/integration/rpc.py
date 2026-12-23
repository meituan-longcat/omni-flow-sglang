"""Collective RPC framing and dispatch, independent of resource ownership.

Single-frame requests use the upstream codec; native correlated requests use
an eight-byte identifier and typed MessagePack payload. Framing never manufactures a
completion ACK; dispatch retains peer agreement and the native drain boundary.
"""
import inspect
import pickle
import importlib
from abc import ABC, abstractmethod
from enum import Enum
from dataclasses import dataclass
from typing import Any


def format_rpc_error(error, *, related=()):
    """Project complete exception diagnostics into the existing message string.

    This never classifies physical completion or mutates exception ownership.
    Omit stack frames/locals while retaining visible chains, notes and groups.
    """
    try:
        import sys
        import traceback
        seen = set()
        def remember(root):
            pending = [root]
            while pending:
                current = pending.pop()
                if current is None or id(current) in seen:
                    continue
                seen.add(id(current))
                if isinstance(current, BaseExceptionGroup):
                    pending.extend(current.exceptions)
                if current.__cause__ is not None:
                    pending.append(current.__cause__)
                elif not current.__suppress_context__:
                    pending.append(current.__context__)
        remember(error)
        extra = []
        for item in related:
            if id(item) not in seen:
                extra.append(item)
                remember(item)
        projected = (BaseExceptionGroup("RPC primary and cleanup failures", [error, *extra])
                     if extra else error)
        rendered = traceback.TracebackException.from_exception(
            projected, limit=0, capture_locals=False, compact=True,
            max_group_width=sys.maxsize, max_group_depth=sys.maxsize)
        return "".join(rendered.format(chain=True)).rstrip()
    except BaseException as diagnostic:
        # Formatting is diagnostic work after the original completion decision.
        # A bad exception __str__/notes must not prevent a settled reply forever.
        try:
            original = f"{type(error).__name__}: {error}"
        except BaseException:
            original = f"{type(error).__name__}: <exception str() failed>"
        return (original + "\n[RPC error diagnostic formatting failed: " +
                type(diagnostic).__name__ + "]")


@dataclass(frozen=True)
class StageRpcResult:
    """Values of one completed scoped call; not an implicit terminal receipt."""
    stage: int
    tp_results: tuple[Any, ...]


class AsyncRpcAdapter(ABC):
    """Explicit startup binding; implementations retain one native RPC owner."""
    version = 1
    native_completion_version = 0
    native_transport_version = 0

    def validate_native_completion_scope(self, scheduler, group):
        raise TypeError("RPC adapter lacks native completion protocol")

    def submit_native_completion(self, scheduler, request, completion):
        raise TypeError("RPC adapter lacks native completion protocol")

    def native_completion_failed(self, failure):
        raise TypeError("RPC adapter lacks native completion protocol")

    @abstractmethod
    def create_scheduler_rpc(self, scheduler): ...

    @abstractmethod
    def install_engine_rpc(self, engine): ...

    @abstractmethod
    async def exchange(self, engine, method, parameters): ...


class RpcExecutionScope(Enum):
    STAGE_LOCAL = "stage_local"


def stage_local_rpc(callback):
    """Declare async physical completion with no cross-stage collective.

    Stage TP collectives belong to scheduler dispatch/poll, not this async
    callback. Blocking compute must use the shared compute adapter. An override
    must declare its own scope; a declaration on another binding is not inherited.
    """
    if not (inspect.iscoroutinefunction(callback) or
            inspect.iscoroutinefunction(getattr(callback, "__call__", None))):
        raise TypeError("stage-local RPC requires an async callable")
    callback._sglang_rpc_scope = RpcExecutionScope.STAGE_LOCAL
    return callback


def resolve_async_rpc_adapter(args):
    from sglang.srt.arg_groups.overrides import resolving_view
    args = resolving_view(args)
    path = getattr(args, "async_rpc_adapter", None)
    if path is None:
        return None
    if not isinstance(path, str) or path.count(":") != 1:
        raise ValueError("async_rpc_adapter must be module:object")
    module, name = path.split(":")
    adapter = getattr(importlib.import_module(module), name)
    if not isinstance(adapter, AsyncRpcAdapter) or adapter.version != 1:
        raise TypeError("async_rpc_adapter requires an AsyncRpcAdapter version 1 binding")
    if adapter.native_transport_version != 1:
        raise TypeError("async_rpc_adapter requires native duplex/typed sender transport version 1")
    if getattr(args, "pp_size", 1) > 1 and (
        getattr(args, "nnodes", 1) != 1 or getattr(args, "dp_size", 1) != 1
    ):
        raise ValueError("stage-local PP RPC transport currently requires one node and one DP replica")
    if getattr(args, "disaggregation_mode", None) not in (None, "null"):
        raise ValueError("stage-local RPC transport requires the ordinary pipeline loop")
    return adapter


def validate_collective_rpc_pipeline(pp_size, *, disaggregation_mode=None, stage_local=False):
    # Early request relay is necessary but not sufficient: an in-flight PP
    # output can still require the previous stage to advance its loop. A WORLD
    # callback at dispatch can prevent that advance. Idle RPC tests cannot
    # establish safety for concurrent generation, including the ordinary loop.
    if pp_size > 1 and not stage_local:
        raise ValueError(
            "collective_rpc is not supported with pp_size > 1 in this pipeline "
            "loop: in-flight microbatches require a nonblocking cross-stage "
            "RPC completion protocol; "
            "PP inference remains supported"
        )


def install_native_rpc_endpoints(scheduler, completions, bindings):
    """Declare expected native operations once without replacing real overrides.

    Native startup agreement validates every actual inherited/instance slot,
    including a conflicting or missing implementation, on the original group.
    This is startup protocol metadata, never a request or resource registry.
    """
    missing = object()
    for name, operation, endpoint in bindings:
        if inspect.getattr_static(scheduler, name, missing) is missing:
            setattr(scheduler, name, endpoint)
        completions.declare_native_endpoint(name, operation)


def bind_native_rpc_endpoints(scheduler, completions):
    """Freeze actual typed bindings after the original sender/group exists."""
    completions.bind_native_endpoints(scheduler, RpcExecutionScope.STAGE_LOCAL)
    # Exact native owner projection only. Dispatch never resolves a Python
    # resource callback or builds a second pending/receipt map from this field.
    scheduler._native_rpc_completions = completions


def dispatch_rpc(scheduler, request, *, pp_size):
    from sglang.srt.managers.io_struct import RpcReqOutput

    native_dispatch = getattr(scheduler, "_native_rpc_completions", None)
    if native_dispatch is not None:
        adapter = getattr(scheduler, "_async_rpc_adapter", None)
        expected_type = getattr(adapter, "native_completions_type", None) if adapter is not None else None
        if expected_type is not None:
            if type(native_dispatch) is not expected_type:
                raise TypeError("typed RPC dispatch requires its original native completion owner")
        elif not callable(getattr(native_dispatch, "dispatch_native", None)):
            raise TypeError("typed RPC dispatch requires its original native completion owner")
        if native_dispatch.dispatch_native(scheduler, request):
            # The original native FIFO retains its admission/receipt and sends
            # its eventual response after physical completion/TP agreement.
            return None

    # Early relay alone does not make an in-flight output ring barrier-safe.
    # Reject before binding or collective execution until that protocol exists.
    stage_local = bool(getattr(request, "rpc_stage_local", False))
    if stage_local and (getattr(scheduler, "_async_rpc_adapter", None) is None
            or not isinstance(request.rpc_correlation, bytes) or len(request.rpc_correlation) != 8):
        return RpcReqOutput(success=False, message="stage RPC requires native correlated transport")
    try:
        validate_collective_rpc_pipeline(pp_size, disaggregation_mode=getattr(
            scheduler, "disaggregation_mode", None), stage_local=stage_local)
    except ValueError as error:
        return RpcReqOutput(success=False, message=str(error))

    frontend_group = getattr(scheduler, "frontend_rpc_group", None)
    callback, error, asynchronous, native_completion = None, None, False, 0
    adapter = getattr(scheduler, "_async_rpc_adapter", None)
    try:
        if (getattr(getattr(scheduler, "request_bridge", None), "_shutdown_started", False)
                and request.method not in ("prepare_native_shutdown", "close_native_resources")):
            raise RuntimeError("worker has entered terminal resource shutdown")
        callback = getattr(scheduler, request.method)
        if not callable(callback):
            raise TypeError("RPC endpoint is not callable")
        # External frontend protocol v2 requires the business owner to mark
        # the actual callback. Local admission cannot authorize a WORLD call.
        if frontend_group is not None and getattr(callback, "_sglang_rpc_node_local", False) is not True:
            raise ValueError("RPC binding must declare node-local execution")
        asynchronous = (
            inspect.iscoroutinefunction(callback)
            or inspect.iscoroutinefunction(getattr(callback, "__call__", None))
        )
        native_completion = getattr(callback, "_sglang_native_completion_version", 0)
        if type(native_completion) is not int or native_completion not in (0, 1):
            raise ValueError("unsupported native RPC completion binding")
        rpc_bridge = getattr(scheduler, "rpc_bridge", None)
        if rpc_bridge is None:
            rpc_bridge = getattr(scheduler, "request_bridge", None)
        if stage_local and ((not asynchronous and not native_completion)
                or getattr(callback, "_sglang_rpc_scope", None) is not RpcExecutionScope.STAGE_LOCAL):
            raise ValueError("RPC binding must declare owned asynchronous stage-local execution")
        if asynchronous and rpc_bridge is None:
            raise ValueError("async RPC requires an installed request bridge")
        if native_completion:
            if asynchronous:
                raise ValueError("native completion requires direct submission of a native receipt")
            if (not isinstance(adapter, AsyncRpcAdapter)
                    or adapter.native_completion_version != native_completion
                    or rpc_bridge is None):
                raise ValueError("RPC binding requires native completion protocol version 1")
    except Exception as failure:
        error = format_rpc_error(failure)

    # Resolve the actual binding before any peer executes a callback. A local
    # missing/overridden method must not send other ranks into a different
    # collective (or into model compute while this rank replies early).
    group = frontend_group
    if group is None:
        group = scheduler.tp_group if stage_local else scheduler.world_group
    if native_completion and error is None:
        try:
            adapter.validate_native_completion_scope(scheduler, group)
        except Exception as failure:
            error = format_rpc_error(failure)
    kind = (asynchronous, native_completion)
    bindings = group.all_gather_object((kind, error)) if group.world_size > 1 else [(kind, error)]
    errors = [failure for _, failure in bindings if failure is not None]
    if errors:
        return RpcReqOutput(success=False, message="; ".join(errors))
    if any(peer_kind != kind for peer_kind, _ in bindings):
        return RpcReqOutput(success=False, message="RPC implementation kind differs between ranks")
    if asynchronous:
        # The installed bridge has already constructed its native loop at
        # startup. Callback failures join its async drain protocol; unconfirmed
        # native submission failures remain fatal and never become early ACKs.
        submit = getattr(rpc_bridge, "submit_rpc", None) or rpc_bridge.submit
        submit(request, callback)
        return None

    if native_completion:
        failure = None
        try:
            completion = callback(**(request.parameters or {}))
            # The adapter validates its concrete native receipt type. Keep it
            # in the original pending queue before peer agreement: a different
            # peer's failed submission must not discard accepted physical IO.
            adapter.submit_native_completion(scheduler, request, completion)
        except BaseException as caught:
            failure = caught
        message = None if failure is None else format_rpc_error(failure)
        errors = group.all_gather_object(message) if group.world_size > 1 else [message]
        errors = [message for message in errors if message is not None]
        if errors:
            # A missing/wrong receipt after numerical work is Unknown. It must
            # not become a settled ordinary failure response on any TP peer.
            adapter.native_completion_failed("; ".join(errors))
        return None

    try:
        callback(**(request.parameters or {}))
    except Exception as failure:
        error = format_rpc_error(failure)
    errors = group.all_gather_object(error) if group.world_size > 1 else [error]
    errors = [failure for failure in errors if failure is not None]
    return RpcReqOutput(success=not errors, message="; ".join(errors))


def recv_rpc_request(socket, flags=0):
    from sglang.srt.managers import io_struct

    frames = socket.recv_multipart(flags=flags)
    if len(frames) not in (1, 2):
        raise ValueError("invalid collective RPC frame count")
    correlated = len(frames) == 2
    if correlated and len(frames[0]) != 8:
        raise ValueError("invalid collective RPC correlation")
    request = (
        pickle.loads(frames[-1])
        if not correlated and io_struct._USE_PICKLE_IPC
        else io_struct.msgpack_decode(frames[-1])
    )
    if not isinstance(request, io_struct.RpcReqInput):
        raise TypeError("collective RPC requires RpcReqInput")
    if request.rpc_correlation is not None:
        raise ValueError("RPC correlation must originate from its transport frame")
    if correlated:
        request.rpc_correlation = frames[0]
    return request


def send_rpc_response(socket, request, response):
    from sglang.srt.managers.io_struct import sock_send, msgpack_encode

    correlation = request.rpc_correlation
    if correlation is None:
        sock_send(socket, response)
    else:
        if not isinstance(correlation, bytes) or len(correlation) != 8:
            raise ValueError("invalid collective RPC correlation")
        socket.send_multipart([correlation, msgpack_encode(response)])
