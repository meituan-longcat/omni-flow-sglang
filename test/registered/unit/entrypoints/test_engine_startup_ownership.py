"""Nested launch stages leave caller-owned processes alive until RPC closes."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from sglang.srt.entrypoints import engine as module
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.process_lifecycle import cleanup_processes_on_error
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def clear_context():
    reset_context()
    yield
    reset_context()


@pytest.mark.parametrize("stage", ["scheduler", "detokenizer", "tokenizer"])
@pytest.mark.parametrize("close_fails", [False, True])
@pytest.mark.parametrize("with_daemon", [False, True])
def test_guarded_launch_retains_children_until_native_close(stage, close_fails, with_daemon):
    owner = object.__new__(Engine)
    scheduler = MagicMock(pid=123)
    detokenizer = MagicMock(pid=124)
    daemons = [MagicMock(pid=125)] if with_daemon else []
    events = []
    context, transport = MagicMock(), MagicMock()

    def close():
        events.append("close")
        if close_fails:
            raise RuntimeError("close unconfirmed")

    transport.close.side_effect = close

    def init_rpc(engine, ports):
        engine._native_rpc_transport = transport
        engine._rpc_context = context
        engine.send_to_rpc = object()
        engine._native_worker_shutdown_required = True

    @cleanup_processes_on_error("scheduler_procs")
    def launch_scheduler(cls, args, ports, target, *, scheduler_procs=None):
        scheduler_procs.append(scheduler)
        if stage == "scheduler":
            raise ValueError("startup sentinel")
        return SimpleNamespace(all_child_pids=[scheduler.pid]), scheduler_procs

    if stage == "detokenizer":
        detokenizer.start.side_effect = ValueError("startup sentinel")
    args = ServerArgs(model_path="dummy", tokenizer_worker_num=1,
                      weight_cache_mode="daemon" if with_daemon else "off")
    args.check_server_args = MagicMock()
    ports = SimpleNamespace(detokenizer_ipc_name="unused")
    expected = [scheduler] if stage == "scheduler" else [scheduler, detokenizer]
    with (
        patch.object(module, "configure_logger"),
        patch.object(module, "_set_envs_and_config"),
        patch.object(module, "load_plugins"),
        patch.object(module.atexit, "register"),
        patch.object(module.PortArgs, "init_new", return_value=ports),
        patch.object(Engine, "_init_rpc_socket", init_rpc),
        patch.object(Engine, "_launch_weight_cache_daemons", return_value=daemons),
        patch.object(Engine, "_terminate_weight_cache_daemons",
                     side_effect=lambda procs: events.append("daemon_reap")) as daemon_reap,
        patch.object(Engine, "_launch_scheduler_processes", classmethod(launch_scheduler)),
        patch.object(module.mp, "Process", return_value=detokenizer),
        patch.object(Engine, "init_tokenizer_manager_func", side_effect=ValueError("startup sentinel")),
        patch.object(Engine, "_terminate_owned_processes", side_effect=lambda procs: events.append("reap")) as reap,
        pytest.raises((ValueError, RuntimeError), match="close unconfirmed" if close_fails else "startup sentinel"),
    ):
        owner.__init__(server_args=args)

    if close_fails:
        assert events == ["close"]
        assert owner._owned_processes == expected
        assert owner._native_rpc_transport is transport
        context.term.assert_not_called()
        reap.assert_not_called()
        daemon_reap.assert_not_called()
        assert owner._weight_cache_daemon_procs == daemons
    else:
        assert events == ["close", "reap"] + (["daemon_reap"] if with_daemon else [])
        reap.assert_called_once_with(expected)
        context.term.assert_called_once_with()
        assert owner._owned_processes == []
        assert owner._weight_cache_daemon_procs == []
        if with_daemon:
            daemon_reap.assert_called_once_with(daemons)


@pytest.mark.parametrize("supplied", [False, True])
def test_launch_guard_only_reaps_its_own_ledger(supplied):
    process = object()
    owner = SimpleNamespace(_terminate_owned_processes=MagicMock())
    ledger = []

    @cleanup_processes_on_error("processes")
    def launch(cls, *, processes=None):
        processes.append(process)
        raise ValueError("startup sentinel")

    with pytest.raises(ValueError, match="startup sentinel"):
        launch(owner, **({"processes": ledger} if supplied else {}))
    if supplied:
        assert ledger == [process]
        owner._terminate_owned_processes.assert_not_called()
    else:
        owner._terminate_owned_processes.assert_called_once_with([process])


def test_legacy_scheduler_override_does_not_receive_ledger():
    args = ServerArgs(model_path="dummy", tokenizer_worker_num=1)
    args.check_server_args = MagicMock()

    class LegacyEngine(Engine):
        @classmethod
        def _launch_scheduler_processes(cls, server_args, port_args, target):
            raise ValueError("legacy override reached")

    with (
        patch.object(module, "configure_logger"),
        patch.object(module, "_set_envs_and_config"),
        patch.object(module, "load_plugins"),
        patch.object(LegacyEngine, "_terminate_owned_processes") as reap,
        pytest.raises(ValueError, match="legacy override reached"),
    ):
        LegacyEngine._launch_subprocesses(
            server_args=args,
            init_tokenizer_manager_func=MagicMock(),
            run_scheduler_process_func=MagicMock(),
            run_detokenizer_process_func=MagicMock(),
            port_args=SimpleNamespace(),
        )
    reap.assert_called_once_with([])


def test_failed_daemon_reap_retains_ledger_for_retry():
    owner = object.__new__(Engine)
    daemon = MagicMock(pid=123)
    owner._owned_processes = []
    owner._weight_cache_daemon_procs = [daemon]
    owner._startup_cleanup_pending = True
    with (
        patch.object(owner, "_close_rpc_socket"),
        patch.object(owner, "_close_external_frontends"),
        patch.object(owner, "_terminate_owned_processes"),
        patch.object(owner, "_terminate_weight_cache_daemons",
                     side_effect=[RuntimeError("daemon still alive"), None]) as reap,
    ):
        with pytest.raises(RuntimeError, match="daemon still alive"):
            owner.shutdown()
        assert owner._weight_cache_daemon_procs == [daemon]
        assert owner._startup_cleanup_pending
        owner.shutdown()
    assert reap.call_count == 2
    assert owner._weight_cache_daemon_procs == []
    assert not owner._startup_cleanup_pending


def test_standalone_launcher_reaps_daemons_after_scheduler_failure():
    daemon = MagicMock(pid=123)
    args = ServerArgs(model_path="dummy", weight_cache_mode="daemon")
    args.check_server_args = MagicMock()
    events = []
    with (
        patch.object(module, "configure_logger"),
        patch.object(module, "_set_envs_and_config"),
        patch.object(module, "load_plugins"),
        patch.object(Engine, "_launch_weight_cache_daemons", return_value=[daemon]),
        patch.object(Engine, "_launch_scheduler_processes", side_effect=ValueError("scheduler failed")),
        patch.object(Engine, "_terminate_owned_processes", side_effect=lambda procs: events.append("workers")),
        patch.object(Engine, "_terminate_weight_cache_daemons", side_effect=lambda procs: events.append("daemons")) as reap,
        pytest.raises(ValueError, match="scheduler failed"),
    ):
        Engine._launch_subprocesses(args, MagicMock(), MagicMock(), MagicMock(), port_args=SimpleNamespace())
    reap.assert_called_once_with([daemon])
    assert events == ["workers", "daemons"]


def test_standalone_real_children_keep_daemon_until_worker_reap_is_confirmed():
    """Actual launcher/handles, with one injected physical-reap failure."""
    import multiprocessing
    import socket
    import sys
    from sglang.srt.utils import process_lifecycle

    if sys.platform != "linux":
        pytest.skip("owned teardown uses POSIX signals")

    def listen(pipe):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            pipe.send(listener.getsockname()[1])
            pipe.recv()

    ctx = multiprocessing.get_context("fork")
    worker_parent, worker_child = ctx.Pipe()
    daemon_parent, daemon_child = ctx.Pipe()
    worker = ctx.Process(target=listen, args=(worker_child,))
    daemon = ctx.Process(target=listen, args=(daemon_child,))
    real_worker_reap = Engine._terminate_owned_processes
    real_daemon_reap = Engine._terminate_weight_cache_daemons
    events, exit_callbacks = [], []
    attempts = 0

    def start_daemon(args):
        daemon.start()
        assert daemon_parent.poll(10)
        daemon_parent.recv()
        return [daemon]

    def launch(cls, args, ports, target, *, scheduler_procs=None):
        scheduler_procs.append(worker)
        worker.start()
        assert worker_parent.poll(10)
        worker_parent.recv()
        raise ValueError("scheduler startup sentinel")

    def reap_workers(procs):
        nonlocal attempts
        attempts += 1
        assert procs == [worker]
        if attempts == 1:
            events.append("workers_unconfirmed")
            raise RuntimeError("worker still alive")
        real_worker_reap(procs)
        assert not worker.is_alive()
        events.append("workers_reaped")

    def reap_daemons(procs):
        assert not worker.is_alive()
        events.append("daemons_reaped")
        real_daemon_reap(procs, timeout=1)

    args = ServerArgs(model_path="dummy", weight_cache_mode="daemon")
    args.check_server_args = MagicMock()
    try:
        with (
            patch.object(module, "configure_logger"),
            patch.object(module, "_set_envs_and_config"),
            patch.object(module, "load_plugins"),
            patch.object(Engine, "_launch_weight_cache_daemons", side_effect=start_daemon),
            patch.object(Engine, "_launch_scheduler_processes", classmethod(launch)),
            patch.object(Engine, "_terminate_owned_processes", side_effect=reap_workers),
            patch.object(Engine, "_terminate_weight_cache_daemons", side_effect=reap_daemons),
            patch.object(process_lifecycle.atexit, "register", side_effect=exit_callbacks.append),
            patch.object(process_lifecycle.atexit, "unregister") as unregister,
        ):
            with pytest.raises(BaseExceptionGroup, match="cleanup is unconfirmed") as caught:
                Engine._launch_subprocesses(args, MagicMock(), MagicMock(), MagicMock(), port_args=SimpleNamespace())
            error = caught.value
            assert isinstance(error.exceptions[0], ValueError)
            assert str(error.exceptions[0]) == "scheduler startup sentinel"
            assert str(error.exceptions[1]) == "worker still alive"
            owner = error.cleanup_owner
            assert worker.is_alive() and daemon.is_alive()
            assert events == ["workers_unconfirmed"]
            assert owner.pending == {"owned_processes": [worker], "weight_cache_daemon_procs": [daemon]}
            assert len(exit_callbacks) == 1
            owner.close()
            owner.close()
            assert owner.pending == {}
            assert events == ["workers_unconfirmed", "workers_reaped", "daemons_reaped"]
            assert not worker.is_alive() and not daemon.is_alive()
            unregister.assert_called_once_with(exit_callbacks[0])
    finally:
        for process in (worker, daemon):
            if process.pid is not None:
                if process.is_alive():
                    process.kill()
                process.join(timeout=5)
        for pipe in (worker_parent, worker_child, daemon_parent, daemon_child):
            pipe.close()


def test_standalone_caller_ledgers_are_never_reaped_by_guard():
    worker, daemon = object(), object()
    workers, daemons = [], []
    def launch(cls, args, ports, target, *, scheduler_procs=None):
        assert scheduler_procs is not None
        scheduler_procs.append(worker)
        raise ValueError("startup sentinel")
    args = ServerArgs(model_path="dummy", weight_cache_mode="daemon")
    args.check_server_args = MagicMock()
    with (
        patch.object(module, "configure_logger"),
        patch.object(module, "_set_envs_and_config"),
        patch.object(module, "load_plugins"),
        patch.object(Engine, "_launch_weight_cache_daemons", return_value=[daemon]),
        patch.object(Engine, "_launch_scheduler_processes", classmethod(launch)),
        patch.object(Engine, "_terminate_owned_processes") as reap_workers,
        patch.object(Engine, "_terminate_weight_cache_daemons") as reap_daemons,
        pytest.raises(ValueError, match="startup sentinel"),
    ):
        Engine._launch_subprocesses(
            args, MagicMock(), MagicMock(), MagicMock(), port_args=SimpleNamespace(),
            owned_processes=workers, weight_cache_daemon_procs=daemons,
        )
    assert workers == [worker] and daemons == [daemon]
    reap_workers.assert_not_called()
    reap_daemons.assert_not_called()


def test_ordered_guard_rejects_split_owners_before_launch():
    @cleanup_processes_on_error("workers", cleanup_after=(("daemons", "stop_daemons"),))
    def launch(cls, *, workers=None, daemons=None):
        pytest.fail("split lifecycle owners must be rejected before startup")
    with pytest.raises(TypeError, match="supplied together"):
        launch(SimpleNamespace(), workers=[])


def test_atexit_cleanup_has_one_attempt_without_masking_startup_failure():
    from sglang.srt.utils import process_lifecycle
    startup_error = ValueError("original startup")
    cleanup_error = RuntimeError("reap unconfirmed")
    process = object()
    reap = MagicMock(side_effect=cleanup_error)
    callbacks = []
    @cleanup_processes_on_error("workers")
    def launch(cls, *, workers=None):
        workers.append(process)
        raise startup_error
    with patch.object(process_lifecycle.atexit, "register", side_effect=callbacks.append):
        with pytest.raises(BaseExceptionGroup) as caught:
            launch(SimpleNamespace(_terminate_owned_processes=reap))
        assert caught.value.exceptions == (startup_error, cleanup_error)
        owner = caught.value.cleanup_owner
        assert len(callbacks) == 1
        with pytest.raises(RuntimeError, match="reap unconfirmed"):
            callbacks[0]()
        assert reap.call_count == 2  # Initial cleanup plus one atexit attempt.
        assert len(callbacks) == 1 and owner.pending == {"workers": [process]}
        reap.side_effect = None
        owner.close()
        owner.close()
        assert reap.call_count == 3 and owner.pending == {}


def test_ordered_retry_only_reaps_pending_daemons_after_worker_success():
    from sglang.srt.utils import process_lifecycle
    worker, daemon = object(), object()
    reap_workers = MagicMock()
    reap_daemons = MagicMock(side_effect=[RuntimeError("daemon still alive"), None])
    callbacks = []
    @cleanup_processes_on_error("workers", cleanup_after=(("daemons", "stop_daemons"),))
    def launch(cls, *, workers=None, daemons=None):
        workers.append(worker)
        daemons.append(daemon)
        raise ValueError("startup sentinel")
    with (
        patch.object(process_lifecycle.atexit, "register", side_effect=callbacks.append),
        patch.object(process_lifecycle.atexit, "unregister") as unregister,
    ):
        with pytest.raises(BaseExceptionGroup) as caught:
            launch(SimpleNamespace(_terminate_owned_processes=reap_workers,
                                   stop_daemons=reap_daemons))
        owner = caught.value.cleanup_owner
        assert owner.pending == {"daemons": [daemon]}
        owner.close()
        owner.close()
        reap_workers.assert_called_once_with([worker])
        assert reap_daemons.call_count == 2 and owner.pending == {}
        unregister.assert_called_once_with(callbacks[0])


@pytest.mark.parametrize("ownership", ["implicit", "implicit_reap_failure", "caller"])
def test_follower_grpc_failure_preserves_same_ordered_owner(ownership):
    from sglang.srt.utils import process_lifecycle
    worker, daemon = object(), object()
    workers, daemons, events = [], [], []
    attempts = 0
    def launch(cls, args, ports, target, *, scheduler_procs=None):
        scheduler_procs.append(worker)
        return SimpleNamespace(wait_for_ready=MagicMock(), scheduler_infos=[{}]), scheduler_procs
    def reap_workers(procs):
        nonlocal attempts
        assert procs == [worker]
        attempts += 1
        if ownership == "implicit_reap_failure" and attempts == 1:
            events.append("workers_unconfirmed")
            raise RuntimeError("worker still alive")
        events.append("workers")
    def reap_daemons(procs):
        assert procs == [daemon]
        events.append("daemons")
    args = ServerArgs(model_path="dummy", weight_cache_mode="daemon")
    args.check_server_args = MagicMock()
    kwargs = dict(owned_processes=workers, weight_cache_daemon_procs=daemons) if ownership == "caller" else {}
    with (
        patch.object(module, "configure_logger"),
        patch.object(module, "_set_envs_and_config"),
        patch.object(module, "load_plugins"),
        patch.object(module, "get_parallel", return_value=SimpleNamespace(node_rank=1)),
        patch.object(module, "start_follower_grpc_server", side_effect=ValueError("follower startup sentinel")),
        patch.object(Engine, "_launch_weight_cache_daemons", return_value=[daemon]),
        patch.object(Engine, "_launch_scheduler_processes", classmethod(launch)),
        patch.object(Engine, "_terminate_owned_processes", side_effect=reap_workers),
        patch.object(Engine, "_terminate_weight_cache_daemons", side_effect=reap_daemons),
        patch.object(process_lifecycle.atexit, "register"),
        patch.object(process_lifecycle.atexit, "unregister"),
    ):
        if ownership == "implicit_reap_failure":
            with pytest.raises(BaseExceptionGroup) as caught:
                Engine._launch_subprocesses(args, MagicMock(), MagicMock(), MagicMock(), port_args=SimpleNamespace(), **kwargs)
            owner = caught.value.cleanup_owner
            assert events == ["workers_unconfirmed"]
            owner.close()
            assert events == ["workers_unconfirmed", "workers", "daemons"]
        else:
            with pytest.raises(ValueError, match="follower startup sentinel"):
                Engine._launch_subprocesses(args, MagicMock(), MagicMock(), MagicMock(), port_args=SimpleNamespace(), **kwargs)
            if ownership == "caller":
                assert events == [] and workers == [worker] and daemons == [daemon]
            else:
                assert events == ["workers", "daemons"]
