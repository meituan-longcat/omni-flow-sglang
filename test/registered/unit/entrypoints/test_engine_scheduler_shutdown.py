"""Scheduler notification must not prevent owned-process recovery."""

import multiprocessing
import socket
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import zmq

from sglang.srt.entrypoints import engine as module
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.managers.io_struct import ShutdownReq
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture
def owner():
    engine = object.__new__(Engine)
    engine._attached = False
    engine.tokenizer_manager = None
    process = MagicMock(pid=123)
    process.is_alive.return_value = True
    engine._owned_processes = [process]
    engine._scheduler_init_result = SimpleNamespace(
        scheduler_processes=[process], stop_grpc_server=MagicMock()
    )
    engine._close_rpc_socket = MagicMock()
    engine._terminate_owned_processes = MagicMock()
    return engine


@pytest.mark.parametrize("missing_socket", [False, True])
def test_shutdown_without_local_ingress_reclaims_owned_processes(owner, missing_socket):
    if missing_socket:
        owner.tokenizer_manager = SimpleNamespace(_subprocess_watchdog=None)
    processes = owner._owned_processes
    with patch.object(module.zmq.Socket, "shadow") as shadow:
        owner.shutdown()
    shadow.assert_not_called()
    processes[0].join.assert_not_called()
    owner._close_rpc_socket.assert_called_once_with()
    owner._terminate_owned_processes.assert_called_once_with(processes)
    assert owner._owned_processes == []
    assert owner._scheduler_init_result.scheduler_processes == []


@pytest.mark.parametrize("send_errno", [zmq.EAGAIN, zmq.ENOTSOCK, zmq.ETERM])
def test_failed_shutdown_notification_still_reclaims_owned_processes(owner, send_errno):
    owner.tokenizer_manager = SimpleNamespace(
        send_to_scheduler=object(), _subprocess_watchdog=None
    )
    processes = owner._owned_processes
    with (
        patch.object(module.zmq.Socket, "shadow"),
        patch(
            "sglang.srt.managers.io_struct.sock_send",
            side_effect=zmq.ZMQError(send_errno),
        ),
    ):
        owner.shutdown()
    processes[0].join.assert_not_called()
    owner._close_rpc_socket.assert_called_once_with()
    owner._terminate_owned_processes.assert_called_once_with(processes)


def test_shutdown_notification_joins_schedulers(owner):
    ingress = object()
    owner.tokenizer_manager = SimpleNamespace(send_to_scheduler=ingress)
    process = owner._owned_processes[0]
    process.is_alive.side_effect = [True, False]
    with (
        patch.object(module.zmq.Socket, "shadow") as shadow,
        patch("sglang.srt.managers.io_struct.sock_send") as send,
        patch.object(module.time, "monotonic", side_effect=[100.0, 100.25]),
    ):
        owner._shutdown_schedulers(timeout=2.0)
    shadow.assert_called_once_with(ingress)
    args, kwargs = send.call_args
    assert args[0] is shadow.return_value
    assert isinstance(args[1], ShutdownReq)
    assert kwargs == {"flags": zmq.NOBLOCK}
    process.join.assert_called_once_with(timeout=1.75)


def test_no_live_schedulers_need_no_notification(owner):
    owner._owned_processes[0].is_alive.return_value = False
    with patch.object(module.zmq.Socket, "shadow") as shadow:
        owner._shutdown_schedulers()
    shadow.assert_not_called()


def _hold_listener(pipe):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        pipe.send(listener.getsockname()[1])
        pipe.recv()


@pytest.mark.skipif(sys.platform != "linux", reason="owned teardown uses POSIX signals")
@pytest.mark.parametrize("failed_startup", [False, True])
def test_real_teardown_releases_ports_and_preserves_unrelated_child(failed_startup):
    # The child only uses socket/pipe IO; it does not touch inherited CUDA or
    # model state. Exercise actual SIGSTOP/reap and ZMQ context termination.
    ctx = multiprocessing.get_context("fork")
    parent, child = ctx.Pipe()
    other_parent, other_child = ctx.Pipe()
    owned = ctx.Process(target=_hold_listener, args=(child,))
    unrelated = ctx.Process(target=_hold_listener, args=(other_child,))
    rpc_context = zmq.Context()
    rpc_socket = rpc_context.socket(zmq.DEALER)
    try:
        owned.start()
        unrelated.start()
        assert parent.poll(10) and other_parent.poll(10)
        child_port = parent.recv()
        other_parent.recv()
        rpc_port = rpc_socket.bind_to_random_port("tcp://127.0.0.1")
        engine = object.__new__(Engine)
        engine._attached = False
        engine.tokenizer_manager = None
        engine._owned_processes = [owned]
        engine.send_to_rpc = rpc_socket
        engine._rpc_context = rpc_context
        engine._startup_cleanup_pending = failed_startup
        engine._scheduler_init_result = SimpleNamespace(
            scheduler_processes=[owned], stop_grpc_server=lambda: None
        )

        engine.shutdown()
        engine.shutdown()

        assert not owned.is_alive()
        assert unrelated.is_alive()
        assert rpc_socket.closed and rpc_context.closed
        assert engine._owned_processes == []
        for port in (child_port, rpc_port):
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", port))
    finally:
        for proc in (owned, unrelated):
            if proc.pid is not None:
                if proc.is_alive():
                    proc.kill()
                proc.join(timeout=5)
        for pipe in (parent, child, other_parent, other_child):
            pipe.close()
        rpc_socket.close(linger=0)
        if not rpc_context.closed:
            rpc_context.term()
