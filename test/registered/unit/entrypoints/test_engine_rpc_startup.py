"""The parent RPC endpoint must remain owned while scheduler children start."""
import errno
import socket
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import zmq

from sglang.srt.entrypoints import engine as module
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def clear_context():
    reset_context()
    yield
    reset_context()


def test_node_local_follower_owns_its_rpc_endpoint(tmp_path):
    owner = object.__new__(Engine)
    owner.server_args = ServerArgs(model_path="dummy")
    owner.send_to_rpc = None
    owner._rpc_context = None
    ports = SimpleNamespace(rpc_ipc_name=f"ipc://{tmp_path}/rpc", external_frontend_dp_ranks=(1,))
    try:
        with patch.object(module, "get_parallel", return_value=SimpleNamespace(node_rank=1)):
            owner._init_rpc_socket(ports)
        assert owner.send_to_rpc is not None
        assert owner.send_to_rpc.getsockopt(zmq.TYPE) == zmq.DEALER
    finally:
        owner._close_rpc_socket()


def test_parent_rpc_is_bound_before_scheduler_start():
    args = ServerArgs(model_path="dummy", tokenizer_worker_num=1)
    args.check_server_args = MagicMock()
    owner = object.__new__(Engine)
    owner.server_args = ServerArgs(model_path="dummy")
    owner.send_to_rpc = None
    owner._rpc_context = None
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    ports = SimpleNamespace(rpc_ipc_name=f"tcp://127.0.0.1:{port}")

    def scheduler_start(*args, **kwargs):
        with socket.socket() as competitor:
            with pytest.raises(OSError) as error:
                competitor.bind(("127.0.0.1", port))
            assert error.value.errno == errno.EADDRINUSE
        raise RuntimeError("scheduler startup sentinel")

    try:
        with (
            patch.object(module, "configure_logger"),
            patch.object(module, "_set_envs_and_config"),
            patch.object(module, "load_plugins"),
            patch.object(Engine, "_launch_scheduler_processes", side_effect=scheduler_start),
            pytest.raises(RuntimeError, match="scheduler startup sentinel"),
        ):
            Engine._launch_subprocesses(
                server_args=args,
                init_tokenizer_manager_func=MagicMock(),
                run_scheduler_process_func=MagicMock(),
                run_detokenizer_process_func=MagicMock(),
                port_args=ports,
                init_rpc_socket=owner._init_rpc_socket,
            )
    finally:
        owner._close_rpc_socket()
    owner._close_rpc_socket()
    with socket.socket() as competitor:
        competitor.bind(("127.0.0.1", port))


def test_failed_bind_releases_context_without_hanging():
    owner = object.__new__(Engine)
    owner.server_args = ServerArgs(model_path="dummy")
    owner.send_to_rpc = None
    owner._rpc_context = None
    with socket.socket() as competitor:
        competitor.bind(("127.0.0.1", 0))
        competitor.listen()
        ports = SimpleNamespace(rpc_ipc_name=f"tcp://127.0.0.1:{competitor.getsockname()[1]}")
        with patch.object(module, "get_parallel", return_value=SimpleNamespace(node_rank=0)):
            with pytest.raises(zmq.ZMQError) as error:
                owner._init_rpc_socket(ports)
            assert error.value.errno == errno.EADDRINUSE
    assert owner.send_to_rpc is None and owner._rpc_context is None


def test_follower_does_not_bind_parent_endpoint():
    owner = object.__new__(Engine)
    owner.server_args = ServerArgs(model_path="dummy")
    owner.send_to_rpc = None
    owner._rpc_context = None
    with patch.object(module, "get_parallel", return_value=SimpleNamespace(node_rank=1)):
        owner._init_rpc_socket(SimpleNamespace(rpc_ipc_name="not-an-endpoint"))
    assert owner.send_to_rpc is None and owner._rpc_context is None


class ExclusiveSocket:
    def __getattr__(self, name):
        pytest.fail(f"Python accessed native-owned socket: {name}")


def native_rpc_owner():
    owner = object.__new__(Engine)
    owner.send_to_rpc = ExclusiveSocket()
    owner._rpc_context = MagicMock()
    owner._native_rpc_transport = MagicMock()
    return owner


def test_native_rpc_close_precedes_context_and_is_idempotent():
    owner = native_rpc_owner()
    transport, context = owner._native_rpc_transport, owner._rpc_context
    order = MagicMock()
    order.attach_mock(transport.close, "native_close")
    order.attach_mock(context.term, "context_term")

    owner._close_rpc_socket()
    owner._close_rpc_socket()

    assert [call[0] for call in order.mock_calls] == ["native_close", "context_term"]
    assert owner._native_rpc_transport is None
    assert owner.send_to_rpc is None
    assert owner._rpc_context is None


def test_failed_native_close_retains_owners_for_retry():
    owner = native_rpc_owner()
    transport, context, socket = (
        owner._native_rpc_transport, owner._rpc_context, owner.send_to_rpc
    )
    transport.close.side_effect = [RuntimeError("physical close unconfirmed"), None]
    with pytest.raises(RuntimeError, match="physical close unconfirmed"):
        owner._close_rpc_socket()
    assert owner._native_rpc_transport is transport
    assert owner.send_to_rpc is socket
    assert owner._rpc_context is context
    context.term.assert_not_called()

    owner._close_rpc_socket()
    assert transport.close.call_count == 2
    context.term.assert_called_once_with()
    assert owner._native_rpc_transport is None
    assert owner.send_to_rpc is None
    assert owner._rpc_context is None


@pytest.mark.parametrize("fail_install", [False, True])
def test_startup_failure_after_native_handoff_closes_transport(fail_install):
    owner = object.__new__(Engine)
    context, socket, transport = MagicMock(), MagicMock(), MagicMock()
    adapter = MagicMock()

    def install(engine):
        engine._native_rpc_transport = transport
        engine.send_to_rpc = ExclusiveSocket()
        engine._native_worker_shutdown_required = True
        if fail_install:
            raise RuntimeError("startup sentinel")

    def launch(**kwargs):
        kwargs["init_rpc_socket"](SimpleNamespace(rpc_ipc_name="unused"))
        raise RuntimeError("startup sentinel")

    adapter.install_engine_rpc.side_effect = install
    args = ServerArgs(model_path="dummy")
    with (
        patch.object(module, "load_plugins"),
        patch.object(module.atexit, "register"),
        patch.object(module, "get_parallel", return_value=SimpleNamespace(node_rank=0)),
        patch.object(module.zmq, "Context", return_value=context),
        patch.object(module, "get_zmq_socket", return_value=socket),
        patch("sglang.srt.integration.rpc.resolve_async_rpc_adapter", return_value=adapter),
        patch.object(Engine, "_launch_subprocesses", side_effect=launch),
        patch.object(Engine, "_terminate_owned_processes") as terminate,
        pytest.raises(RuntimeError, match="startup sentinel"),
    ):
        owner.__init__(server_args=args)

    transport.close.assert_called_once_with()
    socket.close.assert_not_called()
    context.term.assert_called_once_with()
    terminate.assert_called_once_with([])
    assert owner._native_rpc_transport is None
    assert owner.send_to_rpc is None
    assert owner._rpc_context is None

    with patch.object(owner, "collective_rpc") as rpc:
        owner.shutdown()
        owner.shutdown()
    rpc.assert_not_called()
    transport.close.assert_called_once_with()
    context.term.assert_called_once_with()


def test_startup_cleanup_failure_retains_transport_and_processes():
    owner = object.__new__(Engine)
    context, transport, process = MagicMock(), MagicMock(), MagicMock()
    socket = ExclusiveSocket()
    transport.close.side_effect = RuntimeError("physical close unconfirmed")

    def launch(**kwargs):
        owner._rpc_context = context
        owner._native_rpc_transport = transport
        owner.send_to_rpc = socket
        owner._native_worker_shutdown_required = True
        kwargs["owned_processes"].append(process)
        raise ValueError("startup sentinel")

    args = ServerArgs(model_path="dummy")
    with (
        patch.object(module, "load_plugins"),
        patch.object(module.atexit, "register"),
        patch.object(Engine, "_launch_subprocesses", side_effect=launch),
        patch.object(Engine, "_terminate_owned_processes") as terminate,
        pytest.raises(RuntimeError, match="physical close unconfirmed") as caught,
    ):
        owner.__init__(server_args=args)
    assert isinstance(caught.value.__context__, ValueError)
    assert owner._native_rpc_transport is transport
    assert owner.send_to_rpc is socket
    assert owner._rpc_context is context
    assert owner._owned_processes == [process]
    assert owner._native_worker_shutdown_required is True
    context.term.assert_not_called()
    terminate.assert_not_called()

    transport.close.side_effect = None
    with (
        patch.object(owner, "collective_rpc") as rpc,
        patch.object(owner, "_terminate_owned_processes") as retry_terminate,
    ):
        owner.shutdown()
    rpc.assert_not_called()
    retry_terminate.assert_called_once_with([process])
    assert transport.close.call_count == 2
    context.term.assert_called_once_with()
    assert owner._owned_processes == []
    assert owner._startup_cleanup_pending is False
    assert owner._native_worker_shutdown_required is False
