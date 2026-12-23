"""CPU startup/topology checks; no model or GPU execution."""
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import zmq
from sglang.srt.entrypoints import engine
from sglang.srt.integration.external_frontend import ExternalFrontendLifecycle, ExternalFrontendReady, initialize_external_frontend, validate_external_frontend
from sglang.srt.integration.external_frontend import ExternalFrontendPlacement, bind_local_frontend_ports, local_frontend_dp_ranks
from sglang.srt.managers.io_struct import AbortReq, sock_recv, sock_send
from sglang.srt.managers.scheduler_components.ipc_channels import SchedulerIpcChannels


def args(**changes):
    values = dict(skip_tokenizer_init=True, tokenizer_worker_num=1, detokenizer_worker_num=1,
                  reasoning_parser=None, tool_call_parser=None, resolve_once=lambda: None,
                  check_server_args=lambda: None)
    values.update(changes)
    return NS(**values)


class TestExternalFrontend(unittest.TestCase):
    def test_node_local_placement_requires_complete_domains_and_control_scope(self):
        for node, expected in ((0, (0, 1)), (1, (2, 3))):
            cfg = args(nnodes=2, node_rank=node, tp_size=4, pp_size=1,
                       dp_size=1, attn_dp_size=4,
                       enable_dp_attention_local_control_broadcast=True)
            placement = ExternalFrontendPlacement.from_args(cfg)
            self.assertEqual(placement.dp_ranks, expected)
            validate_external_frontend(cfg, rust_server=False, placement=placement)
            with self.assertRaisesRegex(ValueError, 'placement differs'):
                validate_external_frontend(cfg, rust_server=False,
                    placement=ExternalFrontendPlacement(node, tuple(reversed(expected))))
            cfg.elastic_ep_backend = 'mooncake'
            cfg.max_ep_size = cfg.tp_size
            validate_external_frontend(cfg, rust_server=False, placement=placement)
            cfg.max_ep_size = 8
            with self.assertRaisesRegex(ValueError, 'elastic scheduler membership'):
                validate_external_frontend(cfg, rust_server=False, placement=placement)
            del cfg.elastic_ep_backend, cfg.max_ep_size
            cfg.async_rpc_adapter = 'custom:adapter'
            validate_external_frontend(cfg, rust_server=False, placement=placement)
            del cfg.async_rpc_adapter
            cfg.enable_dp_attention_local_control_broadcast = False
            with self.assertRaisesRegex(ValueError, 'control broadcast'):
                validate_external_frontend(cfg, rust_server=False, placement=placement)
            cfg.attn_dp_size = 1
            with self.assertRaisesRegex(ValueError, 'spans nodes'):
                local_frontend_dp_ranks(cfg)

    def test_node_local_receipt_requires_v2_and_retains_original_owner(self):
        ports = NS()
        placement = ExternalFrontendPlacement(1, (1,))
        bind_local_frontend_ports(ports, placement)
        self.assertEqual(ports.external_frontend_dp_ranks, (1,))
        self.assertNotEqual(ports.scheduler_input_ipc_name, ports.tokenizer_ipc_name)
        lifecycle = ExternalFrontendLifecycle(Mock(), Mock())
        ledger = []
        ready = ExternalFrontendReady(ports.scheduler_input_ipc_name, ports.tokenizer_ipc_name,
                                     protocol_version=1, lifecycle=lifecycle)
        with self.assertRaisesRegex(TypeError, 'version 2'):
            initialize_external_frontend(lambda *_: ready, ports, [], ledger)
        self.assertEqual(ledger, [lifecycle])
        ready = ExternalFrontendReady(ports.scheduler_input_ipc_name, ports.tokenizer_ipc_name,
                                     protocol_version=2, lifecycle=lifecycle)
        self.assertIs(initialize_external_frontend(lambda *_: ready, ports, [], []), ready)

    def test_local_controller_binds_only_its_declared_dp_routes(self):
        from sglang.srt.managers import data_parallel_controller as dp
        from sglang.srt.managers.data_parallel_controller import DPBudget, LoadBalanceMethod
        for rank in (0, 1):
            controller = dp.DataParallelController.__new__(dp.DataParallelController)
            controller.local_dp_ranks = (rank,)
            controller.max_dp_size = 2
            controller.workers = [None, None]
            controller.context = zmq.Context()
            controller.launch_tensor_parallel_group = Mock()
            try:
                with patch.object(dp, 'get_parallel', lambda: NS(dist_init_addr='10.0.0.1:12345')):
                    controller.launch_dp_attention_schedulers(args(), NS())
                ports = controller.launch_tensor_parallel_group.call_args.args[-1]
                self.assertGreater(ports[rank], 0)
                self.assertEqual(ports[1-rank], 0)
                self.assertIsNone(controller.workers[1-rank])
                budget = DPBudget(2)
                for method in (LoadBalanceMethod.TOTAL_REQUESTS, LoadBalanceMethod.TOTAL_TOKENS):
                    self.assertEqual(budget.dispatch(method, ranks=(rank,)), rank)
            finally:
                for socket in controller.workers:
                    if socket is not None:
                        socket.close(linger=0)
                controller.context.term()

    def test_in_process_receipt_registered_before_validation(self):
        ports = NS(scheduler_input_ipc_name="input", tokenizer_ipc_name="output")
        close, shutdown = Mock(), Mock()
        lifecycle = ExternalFrontendLifecycle(close, shutdown)
        ledger = []
        ready = ExternalFrontendReady("wrong", "output", lifecycle=lifecycle)
        with self.assertRaisesRegex(ValueError, "different primary"):
            initialize_external_frontend(lambda *_: ready, ports, [], ledger)
        self.assertEqual(ledger, [lifecycle])
        close.assert_not_called()
        owner = engine.Engine.__new__(engine.Engine)
        owner._owned_frontends = ledger
        close.side_effect = RuntimeError("unconfirmed drain")
        with self.assertRaisesRegex(RuntimeError, "unconfirmed"):
            owner._close_external_frontends()
        self.assertEqual(ledger, [lifecycle])
        close.side_effect = None
        owner._close_external_frontends()
        self.assertEqual(ledger, [])
        shutdown.assert_not_called()

    def test_in_process_owner_requires_ledger_and_single_owner(self):
        ports = NS(scheduler_input_ipc_name="input", tokenizer_ipc_name="output")
        close = Mock()
        lifecycle = ExternalFrontendLifecycle(close, Mock())
        ready = ExternalFrontendReady("input", "output", lifecycle=lifecycle)
        with self.assertRaisesRegex(ValueError, "caller-owned"):
            initialize_external_frontend(lambda *_: ready, ports, [])
        close.assert_called_once()
        ledger = []
        self.assertIs(initialize_external_frontend(lambda *_: ready, ports, [], ledger), ready)
        process = Mock()
        invalid = ExternalFrontendReady("input", "output", process, lifecycle=lifecycle)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            initialize_external_frontend(lambda *_: invalid, ports, [process], [])

    def test_in_process_shutdown_uses_original_owner_before_process_join(self):
        events = []
        process = Mock(pid=123)
        process.is_alive.return_value = True
        process.join.side_effect = lambda **_: events.append("join")
        owner = engine.Engine.__new__(engine.Engine)
        owner._scheduler_init_result = NS(scheduler_processes=[process])
        owner.tokenizer_manager = None
        owner._owned_frontends = [ExternalFrontendLifecycle(
            lambda: events.append("close"), lambda: events.append("shutdown"))]
        owner._shutdown_schedulers(timeout=0)
        self.assertEqual(events, ["shutdown", "join"])
        owner._close_external_frontends()
        self.assertEqual(events, ["shutdown", "join", "close"])

    def test_unsupported_frontends_fail_startup(self):
        for settings, ring in ((dict(skip_tokenizer_init=False), False),
                               (dict(tokenizer_worker_num=2), False),
                               (dict(detokenizer_worker_num=2), False),
                               (dict(nnodes=2), False), (dict(node_rank=1), False), ({}, True)):
            with self.assertRaises(ValueError):
                validate_external_frontend(args(**settings), rust_server=ring)
        with self.assertRaisesRegex(ValueError, "SGLANG_USE_PICKLE_IPC"):
            validate_external_frontend(args(), rust_server=False, pickle_ipc=True)

    def test_handshake_checks_type_version_and_both_addresses(self):
        ports = NS(scheduler_input_ipc_name="input", tokenizer_ipc_name="output")
        process = Mock()
        for ready in (None, ExternalFrontendReady("input", "wrong", process),
                      ExternalFrontendReady("input", "output", process, 2),
                      ExternalFrontendReady("input", "output", Mock())):
            with self.assertRaises((ValueError, TypeError)):
                initialize_external_frontend(lambda *_: ready, ports, [process])

    def test_actual_launcher_binds_before_spawn_and_skips_python_frontends(self):
        events = []
        failure = [None]
        children = []
        ports = NS(scheduler_input_ipc_name="input", tokenizer_ipc_name="output")
        result = NS(wait_for_ready=lambda: events.append("ready"))
        class Launcher:
            _terminate_weight_cache_daemons = staticmethod(engine.Engine._terminate_weight_cache_daemons)
            _set_startup_time = staticmethod(lambda *a, **kw: None)
            _wait_for_rust_crash_dumps_on_sigquit = staticmethod(lambda *a, **kw: None)
            @staticmethod
            def _launch_scheduler_processes(*unused, **kwargs):
                events.append("spawn")
                if failure[0] == "spawn":
                    raise RuntimeError("scheduler startup failed")
                return result, []
            @staticmethod
            def _terminate_owned_processes(processes):
                events.append("cleanup")
                for process in processes:
                    process.close()
        def initialize(given, owned):
            self.assertIs(given, ports)
            process = Mock()
            owned.append(process)
            children.append(process)
            events.append("bind")
            if failure[0] == "bind":
                raise RuntimeError("frontend handshake failed")
            return ExternalFrontendReady("input", "output", process)
        watchdog = Mock()
        watchdog.start.side_effect = lambda: events.append("watchdog")
        patches = dict(configure_logger=lambda _: None, _set_envs_and_config=lambda _: None,
                       load_plugins=lambda: None, resolving_view=lambda value: value,
                       resolve_auto_parsers=lambda _: None,
                       snapshot_context=lambda: None, restore_context=lambda _: None, publish=lambda *a, **kw: None,
                       _server_args_for_logging=lambda _: {},
                       get_model=lambda: NS(remote_instance_weight_loader_start_seed_via_transfer_engine=False,
                                            weight_cache_mode="none"),
                       get_exec=lambda: NS(moe=NS(enable_elastic_expert_backup=False)),
                       get_observability=lambda: NS(enable_metrics=False),
                       get_parallel=lambda: NS(node_rank=0),
                       envs=NS(SGLANG_RUST_SERVER=NS(get=lambda: False),
                               SGLANG_USE_PICKLE_IPC=NS(get=lambda: False)),
                       SubprocessWatchdog=lambda **kwargs: watchdog)
        with ExitStack() as stack:
            for name, value in patches.items():
                stack.enter_context(patch.object(engine, name, value))
            tokenizer = Mock(side_effect=AssertionError("Python tokenizer must not start"))
            returned = engine.Engine._launch_subprocesses.__func__(
                Launcher, args(), tokenizer, Mock(), Mock(), port_args=ports,
                owned_processes=[], weight_cache_daemon_procs=[], external_frontend_init=initialize,
            )
            self.assertEqual(events, ["bind", "spawn", "ready", "watchdog"])
            self.assertEqual(returned[:2], (None, None))
            self.assertIs(returned[4], watchdog)
            tokenizer.assert_not_called()
            # A node-local follower uses the same owner/watchdog/IPC path;
            # it must not enter the ordinary passive follower wait loop.
            events.clear()
            local_ports = NS()
            local_args = args(nnodes=2, node_rank=1, tp_size=2, pp_size=1,
                              dp_size=1, attn_dp_size=2,
                              enable_dp_attention_local_control_broadcast=True)
            placement = ExternalFrontendPlacement.from_args(local_args)
            def local_initialize(given, owned):
                process = Mock()
                owned.append(process)
                events.append('bind')
                return ExternalFrontendReady(given.scheduler_input_ipc_name,
                    given.tokenizer_ipc_name, process, protocol_version=2)
            with patch.object(engine, 'get_parallel', lambda: NS(node_rank=1)):
                returned = engine.Engine._launch_subprocesses.__func__(
                    Launcher, local_args, tokenizer, Mock(), Mock(), port_args=local_ports,
                    external_frontend_init=local_initialize, external_frontend_placement=placement,
                    owned_processes=[], weight_cache_daemon_procs=[])
            self.assertEqual(events, ['bind', 'spawn', 'ready', 'watchdog'])
            self.assertIs(returned[4], watchdog)
            self.assertEqual(local_ports.external_frontend_dp_ranks, (1,))
            # Without a caller-supplied ledger the existing launcher guard
            # reaps the frontend even when no scheduler has started yet.
            for stage, expected in (("bind", ["bind", "cleanup"]),
                                    ("spawn", ["bind", "spawn", "cleanup"])):
                events.clear()
                failure[0] = stage
                with self.assertRaises(RuntimeError):
                    engine.Engine._launch_subprocesses.__func__(
                        Launcher, args(), tokenizer, Mock(), Mock(), port_args=ports,
                        external_frontend_init=initialize,
                    )
                self.assertEqual(events, expected)
                children[-1].close.assert_called_once()
            events.clear()
            with self.assertRaises(ValueError):
                engine.Engine._launch_subprocesses.__func__(
                    Launcher, args(skip_tokenizer_init=False), tokenizer, Mock(), Mock(),
                    port_args=ports, external_frontend_init=initialize,
                )
            self.assertEqual(events, ["cleanup"])

    def test_primary_sockets_match_actual_scheduler_channels(self):
        with TemporaryDirectory() as directory:
            ports = NS(scheduler_input_ipc_name=f"ipc://{directory}/in",
                       tokenizer_ipc_name=f"ipc://{directory}/out", rpc_ipc_name=f"ipc://{directory}/rpc")
            context = zmq.Context()
            ingress, output = context.socket(zmq.PUSH), context.socket(zmq.PULL)
            ingress.bind(ports.scheduler_input_ipc_name)
            output.bind(ports.tokenizer_ipc_name)
            output.setsockopt(zmq.RCVTIMEO, 3000)
            channels = SchedulerIpcChannels.create(port_args=ports, is_rank_zero=True,
                skip_tokenizer_init=True, metrics_enabled=False, enable_scripted_runtime=False)
            channels.recv_from_tokenizer.setsockopt(zmq.RCVTIMEO, 3000)
            try:
                sock_send(ingress, AbortReq(rid="probe"))
                channels.send_to_detokenizer.send_output(sock_recv(channels.recv_from_tokenizer))
                self.assertEqual(sock_recv(output).rid, "probe")
            finally:
                scheduler_context = channels.recv_from_tokenizer.context
                for socket in (channels.recv_from_tokenizer, channels.recv_from_rpc,
                               channels.send_to_tokenizer.socket, channels.send_to_detokenizer.socket):
                    socket.close(linger=0)
                scheduler_context.term()
                ingress.close(linger=0)
                output.close(linger=0)
                context.term()


if __name__ == "__main__":
    unittest.main()
