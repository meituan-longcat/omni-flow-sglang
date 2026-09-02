import torch
from torch import nn
from torch.nn import Parameter

from sglang.jit_kernel.ngram_embedding import compute_n_gram_ids
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.ngram_ignore import (
    compact_token_id_ranges,
    parse_ignore_token_ids,
    token_id_range_mask,
)
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class NgramEmbedding(torch.nn.Module):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        over_embedding_m: int,
        over_embedding_k: int,
        over_embedding_n: int,
        num_embeddings_text: int,
        oe_m_padding_size: int = None,
        ignored_token_ids=None,
    ):
        super().__init__()
        assert (
            over_embedding_n > 1
        ), f"over_embedding_n must be > 1, got {over_embedding_n}"
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.over_embedding_m = over_embedding_m
        self.over_embedding_k = over_embedding_k
        self.over_embedding_n = over_embedding_n
        # oe_m_padding_size: None → 保持旧行为 (padded_m = m)；非 None 时
        # 每段 vocab_size 会被 pad 到该值的倍数（fluentllm 训练侧公式，
        # lion ckpt 的 embP=16 就是这个）。
        self.oe_m_padding_size = oe_m_padding_size
        ignored_ids = parse_ignore_token_ids(ignored_token_ids)
        self.ignored_token_id_ranges = compact_token_id_ranges(ignored_ids)
        if num_embeddings_text is None:
            num_embeddings_text = num_embeddings
        self.word_embeder = VocabParallelEmbedding(
            num_embeddings,
            embedding_dim,
            enable_tp = not is_dp_attention_enabled(),
        )
        self.n_grams = (over_embedding_n - 1) * over_embedding_k
        oe_hidden_dim = embedding_dim // (over_embedding_k * (over_embedding_n - 1))
        self.exclusive_oe_embedder_size_sums = torch.zeros(
            [over_embedding_k * (over_embedding_n - 1) + 1],
            dtype=torch.int32,
            device="cuda",
        )
        for i in range(over_embedding_k * (over_embedding_n - 1)):
            m = int(over_embedding_m + i * 2 + 1)
            if oe_m_padding_size is not None:
                # pad 到 oe_m_padding_size 的倍数（与 fluentllm 训练侧一致）
                m = m + oe_m_padding_size - m % oe_m_padding_size
            self.exclusive_oe_embedder_size_sums[i + 1] = (
                self.exclusive_oe_embedder_size_sums[i] + m
            )
        self.oe_embeder = VocabParallelEmbedding(
            num_embeddings=self.exclusive_oe_embedder_size_sums[-1],
            embedding_dim=oe_hidden_dim,
            enable_tp = not is_dp_attention_enabled(),
        )

        self.oe_projection = nn.Parameter(
            torch.empty(
                (over_embedding_n - 1) * over_embedding_k, oe_hidden_dim, embedding_dim
            ),
            requires_grad=False,
        )

        self.oe_mods = torch.zeros(
            [self.over_embedding_n - 1, self.over_embedding_k], dtype=torch.int32
        )
        self.oe_weights = torch.zeros(
            [self.over_embedding_n - 1, self.over_embedding_k, self.over_embedding_n],
            dtype=torch.int32,
        )
        for n in range(2, self.over_embedding_n + 1):
            for k in range(self.over_embedding_k):
                mod = (
                    self.over_embedding_m
                    + 2 * ((n - 2) * self.over_embedding_k + k)
                    + 1
                )
                self.oe_mods[n - 2][k] = mod
                for delta in range(self.over_embedding_n):
                    self.oe_weights[n - 2][k][delta] = pow(num_embeddings_text, delta, mod) # 在多模场景下，num_embeddings_text可能不等于num_embeddings

    def init_buffers(
        self, max_running_requests: int, chunked_prefill_size: int, device: str
    ):
        max_tokens = max(chunked_prefill_size, max_running_requests)
        self.oe_n_gram_ids = torch.zeros(
            [max_tokens, self.n_grams],
            dtype=torch.int32,
            device=device,
        )
        self.exclusive_req_len_sums = torch.zeros(
            max_running_requests + 1, dtype=torch.int32, device=device
        )

    def ignored_token_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return a CUDA Graph capture-safe mask for configured ignored IDs."""
        return token_id_range_mask(input_ids, self.ignored_token_id_ranges)

    def load_weight(
        self, param: Parameter, weight_name: str, loaded_weight: torch.Tensor
    ):
        if ".embed_tokens." in weight_name:
            param.weight_loader(param, loaded_weight)
        elif "model.ngram_embeddings.embedders." in weight_name:
            index = int(
                weight_name.replace("model.ngram_embeddings.embedders.", "").replace(
                    ".weight", ""
                )
            )
            self._load_oe_embedder_shard(index, loaded_weight)
        elif ".oe_embed_tokens" in weight_name:
            # lion ckpt 命名：model.oe_embed_tokens{i}.weight
            index = int(
                weight_name.replace("model.oe_embed_tokens", "").replace(".weight", "")
            )
            self._load_oe_embedder_shard(index, loaded_weight)
        elif "model.ngram_embeddings.post_projs." in weight_name:
            index = int(
                weight_name.replace("model.ngram_embeddings.post_projs.", "").replace(
                    ".weight", ""
                )
            )
            self.oe_projection[index].copy_(loaded_weight.data.t())
        elif ".oe_embed_proj" in weight_name:
            # lion ckpt 命名：model.oe_embed_proj{i}.weight（shape [D, oe_hidden]，
            # 需要 transpose 到 [oe_hidden, D] 才能落到 self.oe_projection[i]）
            index = int(
                weight_name.replace("model.oe_embed_proj", "").replace(".weight", "")
            )
            self.oe_projection[index].copy_(loaded_weight.data.t())
        else:
            assert False, f"Unknown ngram embedding weight name: {weight_name}"

    def _load_oe_embedder_shard(self, index: int, loaded_weight: torch.Tensor):
        """把第 index 段 oe_embedder 权重塞进拼接后的 self.oe_embeder，做 TP 切片。"""
        oe_weight_start = self.exclusive_oe_embedder_size_sums[index]
        oe_weight_end = self.exclusive_oe_embedder_size_sums[index + 1]
        assert (
            oe_weight_end - oe_weight_start == loaded_weight.shape[0]
        ), f"{oe_weight_end - oe_weight_start=} {loaded_weight.shape[0]=} index={index}"
        tp_start = self.oe_embeder.shard_indices.org_vocab_start_index
        tp_end = self.oe_embeder.shard_indices.org_vocab_end_index
        to_load_start = max(oe_weight_start, tp_start)
        to_load_end = min(oe_weight_end, tp_end)
        if to_load_start >= to_load_end:
            return
        src_start = to_load_start - oe_weight_start
        src_end = to_load_end - oe_weight_start
        dest_start = to_load_start - tp_start
        dest_end = to_load_end - tp_start
        self.oe_embeder.weight.data[dest_start:dest_end] = loaded_weight[
            src_start:src_end
        ]

    def forward(self, input_ids: torch.Tensor, forward_batch: ForwardBatch):
        if (
            forward_batch.forward_mode.is_extend()
            or forward_batch.forward_mode.is_decode()
        ):
            ngram_embedding_info = forward_batch.ngram_embedding_info
            torch.cumsum(
                ngram_embedding_info.req_lens,
                dim=0,
                dtype=torch.int32,
                out=self.exclusive_req_len_sums[1 : 1 + forward_batch.batch_size],
            )
            compute_n_gram_ids(
                ne_n=self.over_embedding_n,
                ne_k=self.over_embedding_k,
                ne_weights=self.oe_weights,
                ne_mods=self.oe_mods,
                tokens=input_ids.to(torch.int32),
                exclusive_ne_embedder_size_sums=self.exclusive_oe_embedder_size_sums,
                exclusive_req_len_sums=self.exclusive_req_len_sums[
                    : forward_batch.batch_size + 1
                ],
                ne_token_table=ngram_embedding_info.token_table,
                row_indices=forward_batch.req_pool_indices,
                column_starts=ngram_embedding_info.column_starts,
                n_gram_ids=self.oe_n_gram_ids[: len(input_ids)],
            )

        # [13, seq_len, hidden_dim]
        all_hidden_states = torch.empty(
            [self.n_grams + 1, len(input_ids), self.embedding_dim],
            dtype=self.oe_projection.dtype,
            device=input_ids.device,
        )
        word_hidden_states = self.word_embeder(input_ids)
        all_hidden_states[0] = word_hidden_states
        # oe_hidden_states: [12, seq_len, hidden_dim / 12]
        oe_hidden_states = self.oe_embeder(
            self.oe_n_gram_ids[: len(input_ids)].permute(1, 0).contiguous()
        )
        torch.bmm(oe_hidden_states, self.oe_projection, out=all_hidden_states[1:])
        mean_hidden_states = all_hidden_states.mean(dim=0)
        # torch.isin is not CUDA Graph capture-safe.  These ranges are fixed
        # at model construction, so comparisons produce the same mask without
        # invalidating decode graph capture.
        if not self.ignored_token_id_ranges:
            return mean_hidden_states
        return torch.where(
            self.ignored_token_mask(input_ids).unsqueeze(-1),
            word_hidden_states.to(mean_hidden_states.dtype),
            mean_hidden_states,
        )
