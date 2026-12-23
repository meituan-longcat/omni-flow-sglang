"""Engine-side RPC transport and owned-process lifecycle helpers.

Extracted from ``sglang.srt.entrypoints.engine.Engine`` so engine entrypoints
remain close to upstream while preserving strict startup/shutdown ordering,
external frontend drainage, and SIGSTOP-gated process-tree teardown.
"""

from __future__ import annotations

import logging
import os
import signal
import time
import zmq

from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import kill_process_tree
from sglang.srt.utils.network import get_zmq_socket

logger = logging.getLogger(__name__)


def terminate_owned_processes(processes) -> None:
    """Stop all owned peers before killing process trees so TP peers never race."""
    started = [proc for proc in processes if proc.pid is not None]
    stopped = []
    try:
        for proc in started:
            if proc.is_alive():
                try:
                    os.kill(proc.pid, signal.SIGSTOP)
                    stopped.append(proc)
                    os.waitid(
                        os.P_PID,
                        proc.pid,
                        os.WSTOPPED | os.WEXITED | os.WNOWAIT,
                    )
                except ProcessLookupError:
                    pass
        for proc in started:
            if proc.is_alive():
                kill_process_tree(proc.pid, wait_timeout=60)
            proc.join(timeout=60)
            if proc.is_alive():
                raise RuntimeError(f"engine child {proc.pid} did not physically exit")
    finally:
        for proc in stopped:
            if proc.is_alive():
                try:
                    os.kill(proc.pid, signal.SIGCONT)
                except ProcessLookupError:
                    pass


def init_engine_rpc_socket(
    engine,
    port_args,
    *,
    get_parallel_fn=None,
    zmq_mod=None,
    get_zmq_socket_fn=None,
) -> None:
    from sglang.srt.entrypoints import engine as engine_module

    parallel = (get_parallel_fn or engine_module.get_parallel)()
    if (
        parallel.node_rank != 0
        and getattr(port_args, "external_frontend_dp_ranks", None) is None
    ):
        return
    from sglang.srt.integration.rpc import resolve_async_rpc_adapter

    adapter = resolve_async_rpc_adapter(engine.server_args)
    zmq_lib = zmq_mod or engine_module.zmq
    context = zmq_lib.Context(2)
    try:
        socket = (get_zmq_socket_fn or engine_module.get_zmq_socket)(
            context,
            zmq_lib.ROUTER if adapter is not None else zmq_lib.DEALER,
            port_args.rpc_ipc_name,
            True,
        )
    except BaseException:
        context.destroy(linger=0)
        raise
    engine._rpc_context = context
    engine.send_to_rpc = socket
    engine._async_rpc_adapter = adapter
    if adapter is not None:
        from sglang.srt.arg_groups.overrides import resolving_view

        engine._native_rpc_participants = tuple(
            range(resolving_view(engine.server_args).pp_size)
        )
        try:
            adapter.install_engine_rpc(engine)
        except BaseException:
            engine._close_rpc_socket()
            raise


async def exchange_stage_local_rpc(engine, method: str, parameters: dict):
    adapter = getattr(engine, "_async_rpc_adapter", None)
    if adapter is None:
        raise ValueError("stage-local RPC requires an explicit async_rpc_adapter")
    return await adapter.exchange(engine, method, parameters)


def close_engine_rpc_socket(engine) -> None:
    transport = getattr(engine, "_native_rpc_transport", None)
    if transport is not None:
        transport.close()
        engine._native_rpc_transport = None
        engine.send_to_rpc = None
    else:
        socket = getattr(engine, "send_to_rpc", None)
        if socket is not None:
            socket.close(linger=0)
            engine.send_to_rpc = None
    context = getattr(engine, "_rpc_context", None)
    if context is not None:
        context.term()
        engine._rpc_context = None


def close_external_frontends(engine) -> None:
    owners = getattr(engine, "_owned_frontends", None)
    while owners:
        owners[-1].close()
        owners.pop()


def cleanup_failed_startup(engine) -> None:
    engine._close_rpc_socket()
    engine._close_external_frontends()
    engine._native_worker_shutdown_required = False
    engine._terminate_owned_processes(engine._owned_processes)
    engine._owned_processes = []
    daemons = getattr(engine, "_weight_cache_daemon_procs", None)
    if daemons:
        engine._terminate_weight_cache_daemons(daemons)
        engine._weight_cache_daemon_procs = []
    engine._startup_cleanup_pending = False


def send_scheduler_shutdown(ingress) -> bool:
    from sglang.srt.entrypoints import engine as engine_module
    from sglang.srt.managers.io_struct import ShutdownReq, sock_send

    try:
        socket = engine_module.zmq.Socket.shadow(ingress)
        sock_send(socket, ShutdownReq(), flags=zmq.NOBLOCK)
    except zmq.ZMQError:
        logger.warning("Could not send ShutdownReq; using forced recovery", exc_info=True)
        return False
    return True


def shutdown_schedulers(engine, timeout: float = 15.0) -> None:
    from sglang.srt.entrypoints import engine as engine_module

    result = getattr(engine, "_scheduler_init_result", None)
    processes = getattr(result, "scheduler_processes", ())
    alive = [proc for proc in processes if proc.pid is not None and proc.is_alive()]
    if not alive:
        return
    manager = getattr(engine, "tokenizer_manager", None)
    ingress = getattr(manager, "send_to_scheduler", None)
    frontends = getattr(engine, "_owned_frontends", ())
    if frontends:
        for frontend in frontends:
            try:
                frontend.shutdown_scheduler()
            except BlockingIOError:
                logger.warning(
                    "Native scheduler shutdown would block; using forced recovery"
                )
                return
    elif ingress is None:
        logger.warning("No local scheduler shutdown socket; using forced recovery")
        return
    else:
        if not send_scheduler_shutdown(ingress):
            return
    deadline = engine_module.time.monotonic() + timeout
    for proc in alive:
        proc.join(timeout=max(0.0, deadline - engine_module.time.monotonic()))
    stragglers = [proc.pid for proc in alive if proc.is_alive()]
    if stragglers:
        logger.warning(
            "Schedulers did not exit after ShutdownReq; forced recovery: %s",
            stragglers,
        )
