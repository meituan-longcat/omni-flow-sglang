"""Independent frontend requests must never rendezvous with another node."""
from datetime import timedelta
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch.distributed as dist
import torch.multiprocessing as mp


def _node_rpc_worker(rank, rendezvous):
    from sglang.srt.distributed import parallel_state as parallel
    from sglang.srt.integration.rpc import dispatch_rpc
    from sglang.srt.managers.io_struct import RpcReqInput

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank,
                            world_size=4, timeout=timedelta(seconds=45))
    group = None
    try:
        # Exercise the actual group factory without acquiring any GPU context.
        with (patch.object(parallel, "is_cuda_alike", return_value=False),
              patch.object(parallel, "get_world_group", return_value=NS(world_size=4, local_rank=0))):
            group = parallel.init_frontend_rpc_group(4, 2)
        assert group.ranks == ([0, 1] if rank < 2 else [2, 3])
        calls = []

        def local(value):
            calls.append(value)
        local._sglang_rpc_node_local = True

        class ForbiddenWorld:
            def all_gather_object(self, _):
                raise AssertionError("node RPC entered WORLD")

        scheduler = NS(frontend_rpc_group=group, world_group=ForbiddenWorld(),
                       local=local, unsafe=lambda: calls.append("unsafe"))
        # Different requests/counts on the two nodes reproduce the dangerous
        # case: a WORLD agreement would mix replies or deadlock.
        for index in range(1 if rank < 2 else 3):
            result = dispatch_rpc(scheduler, RpcReqInput(
                method="local", parameters={"value": (rank // 2, index)}), pp_size=1)
            assert result.success, result.message
        result = dispatch_rpc(scheduler, RpcReqInput(method="unsafe"), pp_size=1)
        assert not result.success and "node-local execution" in result.message
        assert calls == [(rank // 2, index) for index in range(1 if rank < 2 else 3)]
        dist.barrier()
    finally:
        if group is not None:
            group.destroy()
            parallel._FRONTEND_RPC = None
        dist.destroy_process_group()


def test_independent_node_rpc_counts_and_binding_failure(tmp_path):
    mp.spawn(_node_rpc_worker, args=(f"file://{tmp_path}/rendezvous",), nprocs=4, join=True)
