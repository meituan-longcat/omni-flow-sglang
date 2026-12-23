# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Decode context parallel (DCP) layout: per-rank lengths, the owner-rule
local-index filter, and the LSE base of each MLA backend's partials."""

from typing import Optional

import torch

from sglang.srt.runtime_context import get_exec, get_parallel

# NOTE(yhyang201): under DCP, Kimi-K3.1 shards the DSA index-K cache by token like
# the MLA KV instead of replicating it; the indexer merges per-rank top-k exactly.
_dsa_shards_index_k = False


def set_dsa_shards_index_k() -> None:
    """Mark index-K as token-sharded; must run before pools and backends are built."""
    global _dsa_shards_index_k
    _dsa_shards_index_k = True


def dsa_shards_index_k() -> bool:
    return _dsa_shards_index_k and get_parallel().attn_dcp_size > 1


def is_mla_dcp_lse_base_on_e(attention_backend: Optional[str]) -> bool:
    if attention_backend == "dsa":
        # trtllm-gen partials carry a base-2 LSE.
        return dsa_shards_index_k() and get_exec().kernel.dsa_decode_backend != "trtllm"
    return attention_backend in {"flashmla", "cutedsl_mla", "aiter", "triton"}


def dsa_index_k_page_tokens(page_size: int) -> int:
    if dsa_shards_index_k():
        return page_size * get_parallel().attn_dcp_size
    return page_size


def get_dcp_lens(
    lens: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
    start: torch.Tensor | None = None,
    interleave_size: int = 1,
) -> torch.Tensor:
    """Return the KV length owned by one DCP rank.

    Consecutive runs of ``interleave_size`` positions rotate across ranks.  The
    default value preserves the token-interleaved layout used by the generic
    CUDA/ROCm DCP paths; NPU DSA passes its physical KV page size.
    """
    if dcp_size == 1:
        return lens
    if interleave_size < 1:
        raise ValueError(f"interleave_size must be positive, got {interleave_size}")

    cycle_size = dcp_size * interleave_size

    def _count_before(end: torch.Tensor) -> torch.Tensor:
        full_cycles = end // cycle_size
        remainder = end % cycle_size
        rank_remainder = torch.clamp(
            remainder - dcp_rank * interleave_size,
            min=0,
            max=interleave_size,
        )
        return full_cycles * interleave_size + rank_remainder

    if start is None:
        return _count_before(lens)
    return _count_before(start + lens) - _count_before(start)


def localize_dcp_indices(
    indices: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
    interleave_size: int = 1,
) -> torch.Tensor:
    """Map global DCP indices to one rank, using ``-1`` for non-local rows."""
    if dcp_size == 1:
        return indices
    if interleave_size < 1:
        raise ValueError(f"interleave_size must be positive, got {interleave_size}")

    interleave_block = torch.div(indices, interleave_size, rounding_mode="floor")
    is_local = (indices >= 0) & (interleave_block % dcp_size == dcp_rank)
    local_block = torch.div(interleave_block, dcp_size, rounding_mode="floor")
    local_indices = local_block * interleave_size + indices % interleave_size
    return torch.where(is_local, local_indices, torch.full_like(indices, -1))


def maybe_dcp_kernel_indices(
    indices: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
    interleave_size: int | None = None,
) -> torch.Tensor:
    """Widened logical slots -> this rank's physical rows.

    Owner rule: slot % dcp_size == dcp_rank, row = slot // dcp_size. The run
    starts page-aligned, so a strided view selects the owned slots without a mask.
    """
    if dcp_size == 1:
        return indices
    interleave = (
        get_dcp_interleave_size() if interleave_size is None else int(interleave_size)
    )
    if interleave <= 1:
        return indices[dcp_rank::dcp_size] // dcp_size
    block = torch.div(indices, interleave, rounding_mode="floor")
    owned = (indices >= 0) & (block % dcp_size == dcp_rank)
    owned_idx = indices[owned]
    owned_block = block[owned]
    return torch.div(owned_block, dcp_size, rounding_mode="floor") * interleave + (
        owned_idx % interleave
    )


def get_dcp_interleave_size(default: int = 1) -> int:
    """Return the active DCP interleave unit (1 for token-cyclic, >1 for page/block-cyclic)."""
    parallel = get_parallel()
    try:
        raw = getattr(parallel, "dcp_interleave_size", None)
    except (ValueError, RuntimeError):
        raw = None
    if raw is None:
        return max(1, int(default))
    return max(1, int(raw))


def dcp_widened_to_local_row(
    widened: torch.Tensor,
    dcp_size: int,
    interleave_size: int = 1,
) -> torch.Tensor:
    """Collapse a widened DCP logical slot into its rank-local row."""
    if dcp_size <= 1:
        return widened
    if interleave_size <= 1:
        return torch.div(widened, dcp_size, rounding_mode="floor")
    block = torch.div(widened, interleave_size, rounding_mode="floor")
    local_block = torch.div(block, dcp_size, rounding_mode="floor")
    return local_block * interleave_size + (widened % interleave_size)


def dcp_owner_mask(
    positions_or_locs: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
    interleave_size: int = 1,
) -> torch.Tensor:
    """Boolean ownership mask for positions or widened slots under DCP."""
    if dcp_size <= 1:
        return torch.ones_like(positions_or_locs, dtype=torch.bool)
    if interleave_size <= 1:
        return (positions_or_locs % dcp_size) == dcp_rank
    return (
        torch.div(positions_or_locs, interleave_size, rounding_mode="floor") % dcp_size
    ) == dcp_rank


def filter_dcp_local_kv_indices(
    kv_indices: torch.Tensor,
    interleave_size: int | None = None,
):
    """Keep this rank's share of a read-index tensor, still WIDENED.

    Selection only; the caller collapses via translate_dcp_read_ids.
    """
    parallel = get_parallel()
    if parallel.dcp_enabled:
        interleave = (
            get_dcp_interleave_size()
            if interleave_size is None
            else int(interleave_size)
        )
        kv_indices = kv_indices[
            dcp_owner_mask(kv_indices, parallel.dcp_size, parallel.dcp_rank, interleave)
        ]
    return kv_indices


def filter_dcp_local_chunk_kv_indices(
    kv_indices: torch.Tensor,
    chunk_starts_cpu: torch.Tensor,
    chunk_seq_lens_cpu: torch.Tensor,
    interleave_size: int | None = None,
) -> torch.Tensor:
    parallel = get_parallel()
    if not parallel.dcp_enabled:
        return kv_indices

    dcp_size = parallel.dcp_size
    interleave = (
        get_dcp_interleave_size() if interleave_size is None else int(interleave_size)
    )
    parts = []
    offset = 0
    for start, length in zip(chunk_starts_cpu.tolist(), chunk_seq_lens_cpu.tolist()):
        if interleave <= 1:
            first = (parallel.dcp_rank - start) % dcp_size
            parts.append(kv_indices[offset + first : offset + length : dcp_size])
        elif length > 0:
            chunk = kv_indices[offset : offset + length]
            pos = torch.arange(start, start + length, device=chunk.device, dtype=torch.int64)
            parts.append(chunk[dcp_owner_mask(pos, dcp_size, parallel.dcp_rank, interleave)])
        offset += length
    return torch.cat(parts) if parts else kv_indices[:0]


def remap_dcp_sparse_indices(
    topk_indices: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
    interleave_size: int = 1,
) -> torch.Tensor:
    """Map global sparse token indices to one rank's compact DCP KV layout.

    Keep indices owned by this rank, convert them to local KV positions, and
    stably move them before ``-1`` padding while preserving their score order.
    """
    if dcp_size == 1:
        return topk_indices
    if interleave_size < 1:
        raise ValueError(f"interleave_size must be positive, got {interleave_size}")

    # Float32 is faster than integer division/remainder on Ascend for this hot
    # path.  Keep the math equivalent to localize_dcp_indices above.
    topk_indices_fp32 = topk_indices.to(torch.float32)
    interleave_blocks = torch.floor(topk_indices_fp32 / interleave_size)
    local_owner_mask = (topk_indices_fp32 >= 0) & (
        torch.remainder(interleave_blocks, dcp_size) == dcp_rank
    )
    local_offsets = torch.remainder(topk_indices_fp32, interleave_size)
    local_indices = (
        torch.floor(interleave_blocks / dcp_size) * interleave_size + local_offsets
    )
    remapped_indices = torch.where(
        local_owner_mask,
        local_indices,
        torch.full_like(topk_indices_fp32, -1.0),
    ).to(topk_indices.dtype)

    # Move valid entries before padding without changing their top-k order.
    topk_count = topk_indices.shape[-1]
    original_order = torch.arange(
        topk_count, dtype=torch.float32, device=topk_indices.device
    ).expand_as(topk_indices_fp32)
    pack_keys = original_order + (~local_owner_mask).to(torch.float32) * topk_count
    pack_order = torch.argsort(pack_keys, dim=-1).to(torch.int64)
    return torch.gather(remapped_indices, dim=-1, index=pack_order)


def get_dcp_chain_spec_lens(
    total_kv_lens: torch.Tensor,
    tokens_per_req: int,
    dcp_size: int,
    dcp_rank: int,
    interleave_size: int = 1,
) -> torch.Tensor:
    """Return request-major local KV frontiers for a speculative chain."""
    if tokens_per_req < 1:
        raise ValueError(f"tokens_per_req must be >= 1, got {tokens_per_req}")
    total_kv_lens = total_kv_lens.int()
    steps = torch.arange(
        1, tokens_per_req + 1, dtype=total_kv_lens.dtype, device=total_kv_lens.device
    )
    global_query_lens = total_kv_lens.unsqueeze(1) - tokens_per_req + steps
    global_query_lens = torch.where(
        total_kv_lens.unsqueeze(1) >= tokens_per_req,
        global_query_lens,
        torch.zeros_like(global_query_lens),
    )
    return get_dcp_lens(
        global_query_lens.reshape(-1),
        dcp_size,
        dcp_rank,
        interleave_size=interleave_size,
    ).int()


def update_local_kv_lens_for_dcp(kv_len_arr, interleave_size: int | None = None):
    """In-place per-rank KV length: the start=0 case of get_dcp_lens.

    floor((len - rank - 1) / N) + 1  ==  len // N + (rank < len % N)  for len >= 0
    (bit-identical; see test/registered/cp/test_dcp_layout_unit.py). Kept as an
    in-place mutation because callers (plan_dcp_decode_metadata, the FlashInfer-MLA
    cuda-graph replay path) rely on it.
    """
    parallel = get_parallel()
    if not parallel.dcp_enabled:
        return
    interleave = (
        get_dcp_interleave_size() if interleave_size is None else int(interleave_size)
    )
    kv_len_arr.copy_(
        get_dcp_lens(
            kv_len_arr,
            parallel.dcp_size,
            parallel.dcp_rank,
            interleave_size=interleave,
        )
    )
