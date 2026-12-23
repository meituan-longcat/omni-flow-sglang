"""DCP prefix metadata must retain independent request ownership phases."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from sglang.srt import runtime_context as rc
from sglang.srt.layers.dcp import planner
from sglang.srt.layers.dcp.comm import all_gather_kv_cache_for_dcp

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

class CpuKernel:
    def __init__(self, callback): self.callback=callback
    def __getitem__(self, grid): return self.callback

class TestRaggedPrefixMetadata(unittest.TestCase):
    def metadata(self, lens, width, rank):
        n=len(lens)
        capacity=max(lens)+2
        req_to_token=torch.stack([torch.arange(capacity,dtype=torch.int32)+width*8192*(i+1) for i in range(n)])
        # CPU stand-in for the existing gather kernel; the actual planner still
        # performs all batching, ownership selection and read-ID translation.
        def gather(table,reqs,starts,lengths,offsets,output,stride):
            for i in range(n):
                length=int(lengths[i]);start=int(starts[i]);offset=int(offsets[i])
                output[offset:offset+length]=table[int(reqs[i]),start:start+length]
        translator=SimpleNamespace(translate_dcp_read_ids=lambda ids:ids//width)
        with rc.get_parallel().override(dcp_enabled=True,dcp_size=width,dcp_rank=rank), \
             patch.object(planner,'get_device',return_value=SimpleNamespace(device='cpu')), \
             patch.object(planner,'get_attn_backend',return_value=SimpleNamespace(runner_ids=translator)), \
             patch.object(planner,'create_dcp_kv_indices',CpuKernel(lambda *args:None)):
            result=planner.prepare_decode_context_parallel_metadata(
                seq_lens=torch.tensor([x+1 for x in lens],dtype=torch.int32),
                extend_prefix_lens=torch.tensor(lens,dtype=torch.int32),
                extend_prefix_lens_cpu=lens,
                extend_seq_lens=torch.ones(n,dtype=torch.int32),
                req_pool_indices=torch.arange(n,dtype=torch.int32),
                req_to_token=req_to_token,seq_lens_sum=sum(lens)+n,
                kv_buffer_shape=torch.Size((capacity,1,576)),kv_cache_dtype=torch.float32,
                kv_cache_device='cpu',create_chunked_prefix_cache_kv_indices_fn=CpuKernel(gather))
        expected=torch.tensor([int(req_to_token[i,p])//width for i,length in enumerate(lens)
                               for p in range(length) if int(req_to_token[i,p])%width==rank],dtype=torch.int32)
        return result.dcp_local_prefix_kv_indices,expected

    def test_ragged_request_boundaries_match_independent_owner_reference(self):
        for lens in ([1,1],[1,2],[1346,1,33],[3,5,0,2],[64,128],[0,0]):
            for width in (2,3,4):
                for rank in range(width):
                    with self.subTest(lens=lens,width=width,rank=rank):
                        actual,expected=self.metadata(lens,width,rank)
                        torch.testing.assert_close(actual,expected)

    def test_planned_prefix_rows_fit_real_gather_packing(self):
        lens=[1346,1,33]
        # Reproduces 690 selected rows vs 691 rows required on rank 0 before
        # the fix. The real all-gather packer executes up to its transport.
        for rank in (0,1):
            actual,expected=self.metadata(lens,2,rank)
            k=torch.zeros((actual.numel(),1,512));rope=torch.zeros((actual.numel(),1,64))
            with rc.get_parallel().override(dcp_enabled=True,dcp_size=2,dcp_rank=rank), \
                 patch('sglang.srt.layers.dcp.comm._all_gather_dcp_kv_cache',side_effect=lambda x:torch.repeat_interleave(x,2,dim=0)):
                gathered=all_gather_kv_cache_for_dcp(k,rope,torch.tensor(lens,dtype=torch.int32))
            self.assertEqual(tuple(gathered.shape),(sum(lens),1,576))
            torch.testing.assert_close(actual,expected)

if __name__=='__main__':unittest.main()
