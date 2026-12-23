"""Startup-only contract for an external token-ID frontend on standard IPC.

The frontend owns primary PUSH/PULL sockets and native request lifetime. This
module validates a startup handshake; it owns no sockets, requests or MM state.
"""
from dataclasses import dataclass
from typing import Callable, Optional


def local_frontend_dp_ranks(args):
    """Global DP routes whose complete KV/compute domain lives on this node."""
    from sglang.srt.runtime_context import num_dp_ranks_of
    if args.nnodes < 1 or not 0 <= args.node_rank < args.nnodes:
        raise ValueError('invalid external frontend node placement')
    if args.nnodes == 1:
        return tuple(range(num_dp_ranks_of(args)))
    if (args.pp_size != 1 or args.dp_size != 1 or args.tp_size < 1 or args.attn_dp_size < 1
            or args.tp_size % args.nnodes or args.tp_size % args.attn_dp_size):
        raise ValueError('node-local frontend requires complete attention-DP domains on each node')
    width = args.tp_size // args.nnodes
    domain = args.tp_size // args.attn_dp_size
    if domain < 1 or width % domain:
        raise ValueError('attention-DP domain spans nodes; one local MM cannot own it')
    start = args.node_rank * width // domain
    return tuple(range(start, start + width // domain))


@dataclass(frozen=True)
class ExternalFrontendPlacement:
    """Explicit per-node frontend/control scope, with global DP rank labels."""
    node_rank: int
    dp_ranks: tuple[int, ...]

    @classmethod
    def from_args(cls, args):
        return cls(args.node_rank, local_frontend_dp_ranks(args))


def bind_local_frontend_ports(ports, placement):
    """Declare local IPC names; the concrete frontend still owns every bind."""
    import tempfile
    import uuid
    nonce = uuid.uuid4().hex
    for index, name in enumerate(('scheduler_input_ipc_name', 'tokenizer_ipc_name', 'detokenizer_ipc_name',
                                 'rpc_ipc_name', 'metrics_ipc_name', 'load_collector_ipc_name')):
        setattr(ports, name, f'ipc://{tempfile.gettempdir()}/sglang-ext-{nonce}-{index}')
    ports.external_frontend_dp_ranks = placement.dp_ranks


@dataclass(frozen=True)
class ExternalFrontendLifecycle:
    """Explicit startup/teardown binding for an in-process frontend owner.

    close joins token transport only. shutdown_scheduler additionally sends the
    ordinary ShutdownReq after transport drain; child-process joins remain the
    launcher's responsibility. Neither callback replaces model/MM IO fences.
    Bound callbacks retain the original owner until successful teardown.
    """
    close: Callable[[], None]
    shutdown_scheduler: Callable[[], None]


@dataclass(frozen=True)
class ExternalFrontendReady:
    """Returned only after the native owner has bound both primary endpoints."""
    scheduler_input_ipc_name: str
    tokenizer_ipc_name: str
    process: object = None
    protocol_version: int = 1
    lifecycle: Optional[ExternalFrontendLifecycle] = None


def validate_external_frontend(args, *, rust_server, pickle_ipc=False, placement=None):
    if placement is not None:
        if not isinstance(placement, ExternalFrontendPlacement):
            raise ValueError("external token frontend requires a single node or explicit node-local placement")
        if placement != ExternalFrontendPlacement.from_args(args):
            raise ValueError('external frontend placement differs from scheduler DP domains')
        if args.nnodes < 2:
            raise ValueError('node-local frontend requires multi-node placement')
        if not getattr(args, 'enable_dp_attention_local_control_broadcast', False):
            raise ValueError('node-local frontend requires DP-local control broadcast')
        max_ep_size = getattr(args, 'max_ep_size', None)
        if ((max_ep_size is not None and max_ep_size > args.tp_size)
                or getattr(args, 'enable_elastic_expert_backup', False)
                or getattr(args, 'ep_join_mode', None)):
            raise ValueError('node-local frontend does not support elastic scheduler membership')
    elif getattr(args, "nnodes", 1) != 1 or getattr(args, "node_rank", 0) != 0:
        raise ValueError("external token frontend requires a single node or explicit node-local placement")
    if pickle_ipc:
        raise ValueError("external token frontend requires SGLANG_USE_PICKLE_IPC=0 before imports")
    if rust_server:
        raise ValueError("external token frontend requires ZMQ, not the embedded Rust ring server")
    if not args.skip_tokenizer_init:
        raise ValueError("external token frontend requires skip_tokenizer_init")
    if args.tokenizer_worker_num != 1:
        raise ValueError("external token frontend requires one primary frontend")
    if args.detokenizer_worker_num != 1:
        raise ValueError("external token frontend does not support detokenizer routers")


def initialize_external_frontend(initialize, port_args, owned_processes, owned_frontends=None):
    """Execute the explicit startup binding before any scheduler connects.

    initialize may be a thin native binding or a startup handshake with a Rust
    process. It must wait for successful PUSH.bind(scheduler_input) AND
    PULL.bind(tokenizer_output), then return this concrete endpoint receipt.
    Returning socket addresses before binding is a contract violation.
    The callback registers its process in owned_processes BEFORE starting it,
    including on failed handshakes. The existing launcher/caller ledger owns
    startup failure cleanup and shutdown after scheduler drain. An in-process
    provider returns explicit lifecycle callbacks instead. Its constructor must
    unwind failed binds; the ready owner enters the caller's ledger before any
    receipt validation or scheduler spawn. Request execution uses neither of
    these startup callbacks.
    """
    ready = initialize(port_args, owned_processes)
    # Preserve even a malformed ready receipt's owner for startup rollback.
    if isinstance(ready, ExternalFrontendReady) and ready.lifecycle is not None:
        if not isinstance(ready.lifecycle, ExternalFrontendLifecycle):
            raise TypeError("external frontend requires an explicit lifecycle binding")
        if owned_frontends is None:
            ready.lifecycle.close()
            raise ValueError("in-process frontend requires a caller-owned lifecycle ledger")
        owned_frontends.append(ready.lifecycle)
    version = 2 if getattr(port_args, 'external_frontend_dp_ranks', None) is not None else 1
    if not isinstance(ready, ExternalFrontendReady) or ready.protocol_version != version:
        raise TypeError(f"external frontend startup requires a version {version} endpoint receipt")
    if (ready.process is None) == (ready.lifecycle is None):
        raise ValueError("external frontend requires exactly one process or in-process owner")
    if ready.process is not None and not any(process is ready.process for process in owned_processes):
        raise ValueError("external frontend process must be registered in the startup ledger")
    if (ready.scheduler_input_ipc_name != port_args.scheduler_input_ipc_name
            or ready.tokenizer_ipc_name != port_args.tokenizer_ipc_name):
        raise ValueError("external frontend bound different primary IPC endpoints")
    return ready
