"""Exercise Triton's real MLA pool write door, including its forward callers.

Pool construction is isolated from model startup; setters and GPU kernels are real.
"""
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.kvcache import mla_buffer
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.mem_cache import memory_pool
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MLATokenToKVPool

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def make_write_case(width, rank, rope_dim, dtype, resolved=False):
    pool = object.__new__(MLATokenToKVPool)
    pool.size, pool.page_size, pool.start_layer = 16, 1, 0
    pool.kv_lora_rank, pool.qk_rope_head_dim = 64, rope_dim
    pool.dtype = pool.store_dtype = dtype
    pool.use_dsa = pool.dsa_kv_cache_store_fp8 = False
    pool.write_loc_is_dcp_resolved = resolved
    pool.requires_physical_write_loc = resolved
    pool.kv_buffer = [torch.full((17, 1, 64 + rope_dim), -77., dtype=dtype, device="cuda")]
    backend = object.__new__(TritonAttnBackend)
    backend.use_mla, backend.dcp_size, backend.dcp_rank = True, width, rank
    backend.token_to_kv_pool = pool
    backend.forward_metadata = NS(swa_out_cache_loc=None)
    backend.use_dense_fp8_chunked_prefill = False
    loc = torch.tensor([4, 5, 6, 7], dtype=torch.int64, device="cuda")
    if resolved:
        loc = torch.where(loc % width == rank, loc // width, 0)
    batch = NS(out_cache_loc=loc, out_cache_loc_is_physical=resolved,
               positions=torch.arange(4, device="cuda"), dcp_kv_mask=None)
    layer = NS(layer_id=0, tp_q_head_num=1, qk_head_dim=64 + rope_dim,
               v_head_dim=64, k_scale=None, v_scale=None,
               logit_capping_method="tanh", logit_cap=0)
    k = torch.arange(4 * (64 + rope_dim), dtype=dtype, device="cuda").reshape(4, 1, -1)
    v = k[..., :64]
    parallel = NS(attn_dcp_size=width, attn_dcp_rank=rank, dcp_enabled=width > 1)
    return backend, pool, batch, layer, k, v, parallel


def expected_rows(pool, batch, k, width, rank, resolved):
    result = torch.full_like(pool.kv_buffer[0], -77.)
    for i, loc in enumerate(batch.out_cache_loc.cpu().tolist()):
        if resolved:
            if loc:
                result[loc] = k[i]
        elif width == 1 or loc % width == rank:
            result[loc // width] = k[i]
    return result


@pytest.mark.parametrize("width,rank", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("rope_dim", [0, 64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("resolved", [False, True])
def test_mla_write_rows_and_cuda_graph(width, rank, rope_dim, dtype, resolved):
    backend, pool, batch, layer, k, v, parallel = make_write_case(width, rank, rope_dim, dtype, resolved)
    expected = expected_rows(pool, batch, k, width, rank, resolved)
    def write():
        backend._set_kv_buffer(batch, layer, KVWriteLoc.for_batch(batch), k, v)
    with patch.object(memory_pool, "get_parallel", return_value=parallel), patch.object(mla_buffer, "get_parallel", return_value=parallel):
        write()
        torch.testing.assert_close(pool.kv_buffer[0], expected, rtol=0, atol=0)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            write()  # warm the real writer before graph capture
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            write()
        pool.kv_buffer[0].fill_(-77.)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(pool.kv_buffer[0], expected, rtol=0, atol=0)


class AfterWrite(Exception):
    pass


@pytest.mark.parametrize("mode", ["extend", "decode"])
@pytest.mark.parametrize("scale", [None, 2.])
@pytest.mark.parametrize("rank", [0, 1])
def test_forward_reaches_ownership_aware_writer(mode, scale, rank):
    backend, pool, batch, layer, k, v, parallel = make_write_case(2, rank, 64, torch.bfloat16)
    layer.k_scale = scale
    original = k.clone()
    expected_k = original if scale is None else original / scale
    expected = expected_rows(pool, batch, expected_k, 2, rank, False)
    real_write = backend._set_kv_buffer
    def write_then_stop(*args, **kwargs):
        real_write(*args, **kwargs)
        raise AfterWrite()
    q = torch.zeros_like(k)
    # Stop immediately after the real write: this isolates admission to the KV
    # writer from the unrelated attention-read metadata and collectives.
    with patch.object(memory_pool, "get_parallel", return_value=parallel), patch.object(mla_buffer, "get_parallel", return_value=parallel), patch.object(backend, "_set_kv_buffer", side_effect=write_then_stop):
        with pytest.raises(AfterWrite):
            getattr(backend, "forward_" + mode)(q, k, v, layer, batch)
    torch.cuda.synchronize()
    torch.testing.assert_close(pool.kv_buffer[0], expected, rtol=0, atol=0)
    if mode == "extend":
        torch.testing.assert_close(k, original, rtol=0, atol=0)


def test_unified_mla_requires_physical_loc_mark():
    backend, pool, batch, layer, k, v, parallel = make_write_case(2, 0, 64, torch.bfloat16, True)
    with patch.object(memory_pool, "get_parallel", return_value=parallel):
        with pytest.raises(ValueError, match="not marked physical"):
            backend._set_kv_buffer(batch, layer, KVWriteLoc(batch.out_cache_loc), k, v)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mla_dcp_decode_preserves_gathered_heads_and_natural_lse(dtype):
    """Real decode kernel against dense attention; caller owns DCP collectives."""
    from contextlib import nullcontext
    from unittest.mock import Mock
    from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
    from sglang.srt.layers.attention import triton_backend

    torch.manual_seed(37)
    b, h, dq, dv, splits = 2, 8, 576, 512, 2
    q = torch.randn(b, h, dq, dtype=dtype, device="cuda")
    keys = torch.randn(8, 1, dq, dtype=dtype, device="cuda")
    values = keys[..., :dv]
    backend = object.__new__(TritonAttnBackend)
    backend.use_mla, backend.dcp_size = True, 2
    backend.enable_deterministic = True
    backend.max_kv_splits, backend.page_size = splits, 1
    backend.decode_attention_fwd = decode_attention_fwd
    backend.token_to_kv_pool = NS(get_key_buffer=lambda _: keys, get_value_buffer=lambda _: values)
    backend.forward_metadata = NS(
        kv_indptr=torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda"),
        kv_indices=torch.arange(8, dtype=torch.int64, device="cuda"),
        attn_logits=torch.empty(b, h, splits, dv, dtype=torch.float32, device="cuda"),
        attn_lse=torch.empty(b, h, splits, dtype=torch.float32, device="cuda"),
        num_kv_splits=torch.full((b,), splits, dtype=torch.int32, device="cuda"),
        swa_attn_logits=None, lean_Mp=None, lean_Lp=None, lean_Op=None, lean_locks=None,
    )
    layer = NS(tp_q_head_num=h, qk_head_dim=dq, v_head_dim=dv, layer_id=0,
               scaling=dq ** -0.5, logit_capping_method="tanh", logit_cap=0,
               sliding_window_size=-1, k_scale=None, v_scale=None, xai_temperature_len=-1)
    group = Mock()
    group.all_gather.side_effect = AssertionError("MLA query was already gathered")
    with patch.object(triton_backend, "get_parallel", return_value=NS(dcp_group=group)), patch.object(triton_backend, "use_symmetric_memory", side_effect=lambda _: nullcontext()):
        out, lse = backend.forward_decode(q, None, None, layer, NS(), save_kv_cache=False)
    assert out.shape == (b, h * dv)
    assert lse.shape == (b, h)
    for i, (start, end) in enumerate(((0, 3), (3, 8))):
        scores = q[i].float() @ keys[start:end, 0].float().T * layer.scaling
        expected = scores.softmax(-1) @ values[start:end, 0].float()
        torch.testing.assert_close(out.view(b, h, dv)[i].float(), expected, atol=0.02, rtol=0.02)
        torch.testing.assert_close(lse[i], scores.logsumexp(-1), atol=0.002, rtol=0.002)


@pytest.mark.parametrize("rank", [0, 1])
def test_mla_dense_dcp_prefill_preserves_local_heads(rank):
    """Dense MLA projections are already TP-local, unlike replicated MHA KV."""
    from sglang.srt.layers.attention import triton_backend as tb
    from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
    torch.manual_seed(107)
    n,h,dq,dv=9,8,192,128
    q=torch.randn(n,h,dq,device='cuda',dtype=torch.bfloat16)
    k=torch.randn_like(q);v=torch.randn(n,h,dv,device='cuda',dtype=q.dtype)
    backend=object.__new__(tb.TritonAttnBackend);backend.use_mla=True
    backend.extend_attention_fwd=extend_attention_fwd
    cache=torch.zeros(128,1,576,device='cuda',dtype=q.dtype)
    backend.token_to_kv_pool=NS(get_key_buffer=lambda _:cache,get_value_buffer=lambda _:cache[...,:512])
    backend.forward_metadata=NS(custom_mask=None,compact_mask=None,
     kv_indptr=torch.zeros(2,device='cuda',dtype=torch.int32),kv_indices=torch.empty(0,device='cuda',dtype=torch.int64),
     qo_indptr=torch.tensor([0,n],device='cuda',dtype=torch.int32),max_extend_len=n)
    layer=NS(tp_q_head_num=h,tp_k_head_num=h,qk_head_dim=dq,v_head_dim=dv,layer_id=0,
             k_scale=None,v_scale=None,sliding_window_size=-1,scaling=dq**-0.5,xai_temperature_len=-1)
    with patch.object(tb,'get_parallel',return_value=NS(dcp_group=NS(rank_in_group=rank,world_size=2))):
     out=backend._forward_extend_dcp(q,k,v,layer,NS(),True,0,None).view(n,h,dv)
    scores=torch.einsum('qhd,khd->hqk',q.float(),k.float())*layer.scaling
    scores.masked_fill_(torch.ones(n,n,device='cuda',dtype=torch.bool).triu(1),-float('inf'))
    expected=torch.einsum('hqk,khd->qhd',scores.softmax(-1),v.float())
    torch.testing.assert_close(out.float(),expected,atol=.025,rtol=.025)


@pytest.mark.parametrize("base_e", [False, True])
def test_empty_dcp_shard_contributes_zero(base_e):
    from sglang.kernels.ops.attention.dcp_kernels import correct_attn_out, CPTritonContext

    lses = torch.tensor([[[-float("inf"), -float("inf")]], [[2., 3.]]], device="cuda")
    empty = torch.full((1, 2, 64), float("nan"), device="cuda")
    valid = torch.randn_like(empty)
    corrected = []
    for rank, out in enumerate((empty, valid)):
        part, _ = correct_attn_out(
            out, lses, rank, CPTritonContext(),
            new_output=torch.empty((2, 1, 64), device="cuda"),
            is_lse_base_on_e=base_e,
        )
        corrected.append(part)
    torch.testing.assert_close(corrected[0], torch.zeros_like(corrected[0]), rtol=0, atol=0)
    torch.testing.assert_close(sum(corrected).transpose(0, 1), valid)
