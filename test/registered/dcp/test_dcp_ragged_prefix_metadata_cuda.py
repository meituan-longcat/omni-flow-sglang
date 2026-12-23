"""Exercise real prefix-index kernels and read translation without model weights."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.attention.kv_indices import create_chunked_prefix_cache_kv_indices
from sglang.srt import runtime_context as rc
from sglang.srt.layers.dcp import planner
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("width", [2, 3, 4])
@pytest.mark.parametrize("lens", [[1, 1], [1, 2], [1346, 1, 33], [64, 128], [0, 0]])
def test_real_kernel_preserves_each_request_prefix_owner(width, lens):
    count = len(lens)
    capacity = max(lens) + 2
    table_cpu = torch.stack([
        torch.arange(capacity, dtype=torch.int32) + width * 8192 * (i + 1)
        for i in range(count)
    ])
    table = table_cpu.cuda()
    lengths = torch.tensor(lens, dtype=torch.int32, device="cuda")
    for rank in range(width):
        with rc.get_parallel().override(
            dcp_enabled=True, dcp_size=width, dcp_rank=rank,
            attn_dcp_size=width, attn_dcp_rank=rank,
        ):
            translator = RunnerIds(
                req_to_token=table,
                token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
                token_to_kv_pool=SimpleNamespace(id_spaces=lambda: {}),
                page_size=64, device="cuda",
            )
            with patch.object(planner, "get_device", return_value=SimpleNamespace(device="cuda")), \
                 patch.object(planner, "get_attn_backend", return_value=SimpleNamespace(runner_ids=translator)):
                result = planner.prepare_decode_context_parallel_metadata(
                    seq_lens=lengths + 1, extend_prefix_lens=lengths,
                    extend_prefix_lens_cpu=lens,
                    extend_seq_lens=torch.ones(count, dtype=torch.int32, device="cuda"),
                    req_pool_indices=torch.arange(count, dtype=torch.int32, device="cuda"),
                    req_to_token=table, seq_lens_sum=sum(lens) + count,
                    kv_buffer_shape=torch.Size((capacity, 1, 576)),
                    kv_cache_dtype=torch.bfloat16, kv_cache_device="cuda",
                    create_chunked_prefix_cache_kv_indices_fn=create_chunked_prefix_cache_kv_indices,
                )
            expected = torch.tensor([
                int(table_cpu[i, position]) // width
                for i, length in enumerate(lens) for position in range(length)
                if int(table_cpu[i, position]) % width == rank
            ], dtype=torch.int32)
            torch.testing.assert_close(result.dcp_local_prefix_kv_indices.cpu(), expected)
            assert result.dcp_extend_prefix_lens_sum == sum(lens)
            assert result.dcp_kv_buffer.shape == (sum(lens) + count, 1, 576)
